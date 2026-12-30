#pragma once
#include "ConsoleWidgets.h"

namespace alfa::tensorhost
{
// The shape row: the knobs measured for the loaded sound, one bank at a time. Switching the bank only
// changes what is shown; every knob keeps its value and its host parameter.
//   Wave        eight wave feature knobs (host wf0-wf7), relative and bipolar: 0 is the loaded sound
//   Novelty     changes a sampler with effects cannot imitate (nv0-nv7), different for every sound
//   Saturation  density, inharmonicity, evolution, texture (ts0-ts3), one-sided: 0 is the loaded sound
//
// A wave knob asks for a move of one measured descriptor of the output (amo.wave-features/1); the sound
// moves through the tensor space and other features may follow. The two words under each knob name the
// measured direction, not a timbre the knob promises.
class WaveControls final : public juce::Component, public juce::SettableTooltipClient
{
public:
    struct Feature
    {
        const char* name;
        const char* lower;
        const char* higher;
        const char* measure;
    };
    static constexpr std::array<Feature, 8> features{{
        {"Tilt", "darker", "brighter", "spectral slope, dB/oct"},
        {"Attack", "softer", "sharper", "onset rise time"},
        {"Sustain", "decays", "holds", "late level against the peak, dB"},
        {"Tail", "shorter", "longer", "decay after release"},
        {"Noisiness", "purer", "noisier", "phase unpredictability"},
        {"Roughness", "smoother", "rougher", "20-150 Hz envelope modulation"},
        {"Motion", "steadier", "moving", "level movement while held, dB"},
        {"Width", "narrower", "wider", "side against mid, dB"},
    }};
    enum Bank
    {
        wave,
        novelty,
        saturation
    };
    // The measured knobs the loaded sound has; an empty name means none.
    struct Measured
    {
        std::array<juce::String, measuredKnobs> names;
    };
    static Measured measuredIn(const nlohmann::json& sound)
    {
        Measured result;
        if (!sound.contains("controls") || !sound.at("controls").contains("banks"))
            return result;
        const auto& banks = sound.at("controls").at("banks");
        for (const std::string bank : {"A", "C"})
            if (banks.contains(bank))
                for (size_t i = 0; i < banks.at(bank).size(); ++i)
                    if (const auto knob = measuredKnob(bank, i, banks.at(bank).at(i)); knob < measuredKnobs)
                        result.names[knob] = juce::String::fromUTF8(
                            banks.at(bank).at(i).at("name").get<std::string>().c_str());
        return result;
    }
    // A short knob name for a measured coordinate name such as "envelope to partial-1-amplitude": the
    // first thing it moves in musical words, "+" when it moves more. The tooltip keeps the full name.
    static juce::String shortName(const juce::String& full)
    {
        auto text = full.upToFirstOccurrenceOf(" + ", false, false).trim();
        const auto more = text.length() < full.trim().length();
        if (text.startsWithChar('-'))
            text = text.substring(1);
        text = text.upToFirstOccurrenceOf(" (", false, false);
        const auto target = text.fromLastOccurrenceOf(" to ", false, false);
        for (const auto& [prefix, word] : {std::pair{"partial-", "Partial "}, std::pair{"mode-", "Mode "}})
            if (target.startsWith(prefix))
            {
                const auto rest = target.substring(juce::String(prefix).length());
                const auto kind = rest.fromFirstOccurrenceOf("-", false, false).isNotEmpty()
                                      ? rest.fromFirstOccurrenceOf("-", false, false)
                                      : rest.fromFirstOccurrenceOf(" ", false, false);
                text = word + juce::String(rest.getIntValue() + 1) +
                       (kind.startsWith("frequency")                              ? " pitch"
                        : kind.startsWith("amplitude") || kind.startsWith("gain") ? " level"
                                                                                  : " " + kind);
            }
        if (text.startsWith("FM depth"))
            text = "FM depth";
        text = text.replace(" Hz", "").replace(" seconds", "");
        return text.substring(0, 1).toUpperCase() + text.substring(1) + (more ? " +" : "");
    }
    WaveControls(Processor& p, alfa::ui::AlfaLookAndFeel& l)
        : processor(p)
        , look(l)
    {
        for (size_t i = 0; i < features.size(); ++i)
        {
            auto knob = std::make_unique<ParameterKnob>(p, "wf" + juce::String(static_cast<int>(i)),
                                                        features[i].name);
            knob->setComponentID("wave.wf" + juce::String(static_cast<int>(i)));
            knob->control().setTooltip(juce::String(features[i].name) + ": " + features[i].measure +
                                       ". Turn toward " + features[i].lower + " or " + features[i].higher +
                                       "; 0 is the loaded sound. Double-click resets.");
            addAndMakeVisible(*knob);
            knobs[i] = std::move(knob);
        }
        static constexpr std::array<const char*, 4> kinds{
            "Density: how many places of the spectrum sound at once",
            "Inharmonicity: how far the spectrum lies off the harmonics of the note",
            "Evolution: how far the timbre travels during the note",
            "Texture: how strongly the sound flutters inside its bands"};
        for (size_t i = 0; i < measured.size(); ++i)
        {
            const auto kind = i < noveltyKnobs ? juce::String() : juce::String(kinds[i - noveltyKnobs]);
            const auto id = Processor::measuredId(i);
            measured[i] =
                std::make_unique<ParameterKnob>(p, id, kind.upToFirstOccurrenceOf(":", false, false));
            measured[i]->setComponentID("wave." + id);
            measured[i]->control().setTooltip(kind + ". 0 is the loaded sound. Double-click resets.");
            addChildComponent(*measured[i]);
        }
        reset.setComponentID("wave.reset");
        reset.setTooltip("Return the knobs shown here to the loaded sound");
        reset.onClick = [this]
        {
            for (size_t i = 0; i < 8 && bank == wave; ++i)
                processor.setParameterValue("wf" + juce::String(static_cast<int>(i)), 0.0f);
            for (size_t i = 0; i < measured.size(); ++i)
                if (bankOf(i) == bank)
                    processor.setParameterValue(Processor::measuredId(i), 0.0f);
        };
        addAndMakeVisible(reset);
        static constexpr std::array<std::array<const char*, 2>, 3> choices{
            {{"Wave", "Measured features of the output, from darker to brighter and so on"},
             {"Novelty", "Changes of this sound that a sampler with effects cannot imitate"},
             {"Saturation", "Fuller timbre in four measured ways"}}};
        for (size_t i = 0; i < choice.size(); ++i)
        {
            choice[i].setButtonText(choices[i][0]);
            choice[i].setTooltip(choices[i][1]);
            choice[i].setComponentID("wave.bank" + juce::String(static_cast<int>(i)));
            choice[i].setClickingTogglesState(true);
            choice[i].setRadioGroupId(4102);
            choice[i].onClick = [this, i]
            {
                if (!choice[i].getToggleState())
                    return;
                processor.uiSettings().setProperty("shape_bank", static_cast<int>(i), nullptr);
                update();
            };
            addChildComponent(choice[i]);
        }
    }
    // `mask`: the wave features this sound answers to. Debug shows all eight.
    void showFeatures(const std::array<bool, 8>& mask, const Measured& found, bool debug)
    {
        detailed = debug;
        features_ = mask;
        found_ = found;
        for (size_t i = 0; i < noveltyKnobs; ++i)
        {
            measured[i]->title().setText(shortName(found.names[i]), juce::dontSendNotification);
            measured[i]->control().setTooltip("Moves " + found.names[i] +
                                              ", with pitch and loudness held. 0 is the loaded sound. "
                                              "Double-click resets.");
        }
        update();
    }
    bool hasKnobs() const { return offers(wave) || offers(novelty) || offers(saturation); }
    // Short editors drop the direction words (the tooltips keep them) so the row needs less height.
    void setCompact(bool shouldBeCompact)
    {
        if (compact == shouldBeCompact)
            return;
        compact = shouldBeCompact;
        resized();
        repaint();
    }
    static int preferredHeight(bool compactRow) { return compactRow ? 104 : 132; }
    // Called at the editor's timer rate with the live spectral slope (dB/oct), if the output is sounding.
    void refresh(std::optional<float> tilt)
    {
        const auto waves = processor.wavesReach.load();
        bool moved = false;
        for (size_t i = 0; i < knobs.size() && bank == wave; ++i)
            moved = moved || std::abs(knobs[i]->control().getValue()) > 1e-6;
        for (size_t i = 0; i < measured.size(); ++i)
            moved = moved || (bankOf(i) == bank && std::abs(measured[i]->control().getValue()) > 1e-6);
        reset.setEnabled(moved);
        // The note shows the slope to 0.1 dB/oct, so only a visible change repaints.
        if (tilt)
            tilt = std::round(*tilt * 10.0f) / 10.0f;
        if (waves != wavesActive || tilt.has_value() != liveTilt.has_value() ||
            (tilt && std::abs(*tilt - *liveTilt) > 0.05f))
        {
            wavesActive = waves;
            liveTilt = tilt;
            for (auto& knob : knobs)
            {
                knob->control().getProperties().set(alfa::ui::AlfaLookAndFeel::dimmedProperty, !waves);
                knob->setAlpha(waves ? 1.0f : 0.55f);
                knob->control().repaint();
            }
            repaint();
        }
    }
    void paint(juce::Graphics& g) override
    {
        const auto& t = look.theme();
        const auto active = wavesActive || bank != wave;
        juce::String shapeNote =
            bank == novelty      ? "what a sampler with effects cannot imitate"
            : bank == saturation ? "fuller timbre, 0 is the loaded sound"
            : wavesActive        ? "eight measured features, 0 is the loaded sound"
                          : "this sound has no wave feature mapping yet; the knobs are kept but do nothing";
        if (!detailed)
            shapeNote.clear();
        else if (bank == wave && wavesActive && liveTilt)
            shapeNote << ", tilt now " << juce::String(*liveTilt, 1) << " dB/oct";
        titled(g, waveArea, "Shape", shapeNote, reset.getX(), active);
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(9.5f));
        for (size_t i = 0; i < knobs.size() && !compact; ++i)
        {
            if (!knobs[i]->isVisible())
                continue;
            // Direction words at the ends of the arc, and the live slope under Tilt.
            const auto cell = knobs[i]->getBounds();
            auto words = juce::Rectangle<int>(cell.getX(), cell.getBottom(), cell.getWidth(), 12);
            g.setColour(t.mod.withAlpha(wavesActive ? 0.9f : 0.5f));
            g.drawText(features[i].lower, words.removeFromLeft(words.getWidth() / 2).withTrimmedRight(4),
                       juce::Justification::centredRight);
            g.setColour(t.accent.withAlpha(wavesActive ? 0.9f : 0.5f));
            g.drawText(features[i].higher, words.withTrimmedLeft(4), juce::Justification::centredLeft);
        }
    }
    void resized() override
    {
        waveArea = getLocalBounds();
        // Title row: reset at the right of the shape panel; knobs fill the rest with their direction words.
        auto inner = waveArea.reduced(10, 6);
        auto title = inner.removeFromTop(22);
        reset.setBounds(title.removeFromRight(56).reduced(0, 1));
        title.removeFromLeft(70); // "Shape"
        for (auto& button : choice)
            if (button.isVisible())
                button.setBounds(title.removeFromLeft(84).reduced(2, 0));
        inner.removeFromBottom(compact ? 0 : 12);
        std::vector<juce::Component*> row;
        for (auto& knob : knobs)
            if (knob->isVisible())
                row.push_back(knob.get());
        for (auto& knob : measured)
            if (knob->isVisible())
                row.push_back(knob.get());
        if (row.empty())
            return;
        const auto count = static_cast<int>(row.size());
        const auto cell = juce::jmin(180, inner.getWidth() / count);
        inner.removeFromLeft((inner.getWidth() - count * cell) / 2);
        for (auto* knob : row)
            knob->setBounds(inner.removeFromLeft(cell).reduced(2, 0));
    }

private:
    Processor& processor;
    alfa::ui::AlfaLookAndFeel& look;
    std::array<std::unique_ptr<ParameterKnob>, 8> knobs;
    std::array<std::unique_ptr<ParameterKnob>, measuredKnobs> measured;
    std::array<juce::TextButton, 3> choice;
    std::array<bool, 8> features_{};
    Measured found_;
    int bank = wave;
    static int bankOf(size_t knob) { return knob < noveltyKnobs ? novelty : saturation; }
    bool offers(int which) const
    {
        if (which == wave)
            return std::find(features_.begin(), features_.end(), true) != features_.end();
        for (size_t i = 0; i < found_.names.size(); ++i)
            if (bankOf(i) == which && found_.names[i].isNotEmpty())
                return true;
        return false;
    }
    // Shows the bank the user last chose, or the first one this sound has.
    void update()
    {
        bank = juce::jlimit(0, 2, static_cast<int>(processor.uiSettings().getProperty("shape_bank", 0)));
        const auto available = [this](int which)
        {
            return offers(which) || (which == wave && detailed);
        };
        for (int which = 0; which < 3 && !available(bank); ++which)
            bank = which;
        const auto banks = int{available(wave)} + int{available(novelty)} + int{available(saturation)};
        for (int which = 0; which < 3; ++which)
        {
            auto& button = choice[static_cast<size_t>(which)];
            button.setVisible(available(which) && (banks > 1 || which != wave));
            button.setToggleState(which == bank, juce::dontSendNotification);
        }
        for (size_t i = 0; i < knobs.size(); ++i)
            knobs[i]->setVisible(bank == wave && (detailed || features_[i]));
        for (size_t i = 0; i < measured.size(); ++i)
            measured[i]->setVisible(bankOf(i) == bank && found_.names[i].isNotEmpty());
        resized();
        repaint();
    }
    juce::TextButton reset{"Reset"};
    juce::Rectangle<int> waveArea;
    bool wavesActive = true, compact = false, detailed = false;
    std::optional<float> liveTilt;
    // A raised panel with its title at the left and a quiet note filling the row up to `right`.
    void titled(juce::Graphics& g, juce::Rectangle<int> area, const juce::String& title,
                const juce::String& note, int right, bool live) const
    {
        const auto& t = look.theme();
        alfa::ui::visuals::panel(g, t, area, {});
        auto row = area.reduced(14, 0).withHeight(34).withRight(right - 8);
        g.setColour(live ? t.accent : t.text2.withAlpha(0.6f));
        g.fillEllipse(juce::Rectangle<float>(5, 5).withCentre(
            {static_cast<float>(row.getX()) + 2.5f, static_cast<float>(row.getCentreY())}));
        row.removeFromLeft(13);
        const auto font = alfa::ui::AlfaLookAndFeel::labelFont(12.5f, true);
        g.setColour(t.text);
        g.setFont(font);
        g.drawText(title, row, juce::Justification::centredLeft, false);
        row.removeFromLeft(static_cast<int>(juce::GlyphArrangement::getStringWidth(font, title)) + 14);
        g.setColour(t.text2);
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11.0f));
        g.drawFittedText(note, row, juce::Justification::centredRight, 1, 0.85f);
    }
};
} // namespace alfa::tensorhost
