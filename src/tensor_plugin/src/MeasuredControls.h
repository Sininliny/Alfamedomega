#pragma once
#include "alfa/tensor/Schema.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace alfa::tensorhost
{
// Host knobs over the measured `controls` block of a sound (amo.controls/1): eight for Bank A "novel"
// (nv0-nv7, bipolar), then one per kind of Bank C "timbre saturation" (ts0-ts3, 0 to 1).
constexpr size_t noveltyKnobs = 8;
constexpr std::array<const char*, 4> saturationKinds{"density", "inharmonicity", "evolution", "texture"};
constexpr size_t measuredKnobs = noveltyKnobs + saturationKinds.size();

// The host knob a record of a bank answers to, or measuredKnobs if it has none.
inline size_t measuredKnob(const std::string& bank, size_t index, const nlohmann::json& record)
{
    if (bank == "A")
        return index < noveltyKnobs ? index : measuredKnobs;
    const auto kind =
        std::find(saturationKinds.begin(), saturationKinds.end(), record.at("name").get<std::string>());
    return kind == saturationKinds.end()
               ? measuredKnobs
               : noveltyKnobs + static_cast<size_t>(std::distance(saturationKinds.begin(), kind));
}

// Turns the measured directions of a sound. Every voice follows the directions of its own note, linearly
// between the measured notes:  f(x) = f(loaded) + sum_k knob_k direction_k(note), f = log for log
// coordinates, clamped to the coordinate's range. At 0 no element is written, so the sound is unchanged.
// Prepared on the message thread; apply() neither allocates nor throws. The block is not part of
// stored_tensor_elements: it is a view of the tensors, bounded here by its own shape.
template <typename Scalar>
class MeasuredControls
{
    struct Coordinate
    {
        size_t tensor, index;
        double low, high;
        bool logarithmic;
    };
    std::vector<Coordinate> coordinates_;
    std::vector<double> anchors_;
    std::array<std::vector<double>, measuredKnobs> directions_; // [anchor][coordinate], empty: no such knob
    std::array<double, measuredKnobs> knobs_{};
    std::array<size_t, 4> stride_{};
    std::vector<double> notes_;

public:
    void prepare(const nlohmann::json& block, size_t voices)
    {
        if (!alfa::tensor::schemaIs(block.at("schema"), "amo.controls/1"))
            throw std::invalid_argument("Unsupported measured controls schema");
        if (block.at("voices").get<size_t>() != voices || voices == 0)
            throw std::invalid_argument("Measured controls must cover every voice of the sound");
        const std::array<const char*, 4> names{"activation", "parameters", "routing", "modulation"};
        for (size_t i = 0; i < names.size(); ++i)
            if ((stride_[i] = block.at("voice_stride").at(names[i]).get<size_t>()) > (size_t{1} << 24))
                throw std::invalid_argument("Measured controls lie outside the sound's tensors");
        for (const auto& item : block.at("coordinates"))
        {
            const auto name = std::find(names.begin(), names.end(), item.at("tensor").get<std::string>());
            Coordinate c{static_cast<size_t>(std::distance(names.begin(), name)),
                         item.at("index").get<size_t>(), item.at("min").get<double>(),
                         item.at("max").get<double>(), item.at("log").get<bool>()};
            if (c.tensor == 0 || c.tensor == names.size() || c.index >= stride_[c.tensor] ||
                !std::isfinite(c.low) || !std::isfinite(c.high) || c.low > c.high ||
                (c.logarithmic && c.low <= 0))
                throw std::invalid_argument("Invalid measured control coordinate");
            coordinates_.push_back(c);
        }
        anchors_ = block.at("anchors").get<std::vector<double>>();
        if (anchors_.empty() || anchors_.size() > 128 ||
            std::adjacent_find(anchors_.begin(), anchors_.end(), std::greater_equal<>()) != anchors_.end())
            throw std::invalid_argument("Measured control notes must increase");
        const auto& banks = block.at("banks");
        for (const std::string bank : {"A", "C"})
        {
            if (!banks.contains(bank))
                continue;
            for (size_t i = 0; i < banks.at(bank).size(); ++i)
            {
                const auto& record = banks.at(bank).at(i);
                const auto knob = measuredKnob(bank, i, record);
                if (knob == measuredKnobs)
                    continue;
                if (record.at("directions").size() != anchors_.size())
                    throw std::invalid_argument("A measured control needs one direction per note");
                std::vector<double> flat;
                for (const auto& row : record.at("directions"))
                {
                    const auto values = row.get<std::vector<double>>();
                    if (values.size() != coordinates_.size() ||
                        !std::all_of(values.begin(), values.end(), [](double v) { return std::isfinite(v); }))
                        throw std::invalid_argument(
                            "A measured control direction must cover every coordinate");
                    flat.insert(flat.end(), values.begin(), values.end());
                }
                directions_[knob] = std::move(flat);
            }
        }
        notes_.assign(voices, 60.0);
    }
    bool present() const noexcept { return !notes_.empty(); }
    bool moves() const noexcept
    {
        for (size_t k = 0; k < knobs_.size(); ++k)
            if (knobs_[k] != 0 && !directions_[k].empty())
                return true;
        return false;
    }
    bool setKnobs(std::span<const float> values) noexcept
    {
        for (size_t k = 0; k < knobs_.size(); ++k)
        {
            const double value = k < values.size() ? static_cast<double>(values[k]) : 0.0;
            if (!std::isfinite(value))
                return false;
            knobs_[k] = std::clamp(value, k < noveltyKnobs ? -1.0 : 0.0, 1.0);
        }
        return true;
    }
    void setNote(size_t voice, double note) noexcept
    {
        if (voice < notes_.size())
            notes_[voice] = note;
    }
    void adoptNotes(const MeasuredControls& old) noexcept
    {
        std::copy_n(old.notes_.begin(), std::min(notes_.size(), old.notes_.size()), notes_.begin());
    }
    // `mapped`: parameter, routing and modulation values, already holding the loaded ones.
    void apply(std::array<std::span<Scalar>, 3> mapped) const noexcept
    {
        if (!moves())
            return;
        for (size_t voice = 0; voice < notes_.size(); ++voice)
        {
            // Bracketing measured notes; outside them the nearest one holds.
            size_t above = 0;
            while (above + 1 < anchors_.size() && anchors_[above] < notes_[voice])
                ++above;
            const auto below = above > 0 ? above - 1 : 0;
            const auto gap = anchors_[above] - anchors_[below];
            const auto blend = gap > 0 ? std::clamp((notes_[voice] - anchors_[below]) / gap, 0.0, 1.0) : 0.0;
            for (size_t i = 0; i < coordinates_.size(); ++i)
            {
                double move = 0;
                for (size_t k = 0; k < knobs_.size(); ++k)
                    if (knobs_[k] != 0 && !directions_[k].empty())
                    {
                        const auto from = directions_[k][below * coordinates_.size() + i];
                        const auto to = directions_[k][above * coordinates_.size() + i];
                        move += knobs_[k] * (from + blend * (to - from));
                    }
                if (move == 0)
                    continue;
                const auto& c = coordinates_[i];
                const auto values = mapped[c.tensor - 1];
                const auto position = voice * stride_[c.tensor] + c.index;
                if (position >= values.size())
                    continue; // the user removed this relationship
                auto& element = values[position];
                const auto loaded = static_cast<double>(element);
                if (c.logarithmic && loaded <= 0)
                    continue;
                // A loaded value outside the family's range stays reachable, as in the measurement.
                element =
                    static_cast<Scalar>(std::clamp(c.logarithmic ? loaded * std::exp(move) : loaded + move,
                                                   std::min(c.low, loaded), std::max(c.high, loaded)));
            }
        }
    }
};
} // namespace alfa::tensorhost
