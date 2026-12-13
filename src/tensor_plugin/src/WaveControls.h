#pragma once
#include "ConsoleWidgets.h"

namespace alfa::tensorhost
{
// The eight wave feature knobs (host wf0-wf7). They are relative and bipolar: 0 is the loaded sound.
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
        reset.setComponentID("wave.reset");
        reset.setTooltip("Return all eight wave feature knobs to the loaded sound");
        reset.onClick = [this]
        {
            for (int i = 0; i < 8; ++i)
                processor.setParameterValue("wf" + juce::String(i), 0.0f);
        };
        addAndMakeVisible(reset);

    }
    void showFeatures(const std::array<bool, 8>& mask, bool debug)
    {
        detailed = debug;
        for (size_t i = 0; i < knobs.size(); ++i)
            knobs[i]->setVisible(debug || mask[i]);
        resized();
        repaint();
    }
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
        for (int i = 0; i < 8; ++i)
            moved = moved || std::abs(knobs[static_cast<size_t>(i)]->control().getValue()) > 1e-6;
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
        juce::String shapeNote = wavesActive ? "eight measured features, 0 is the loaded sound"
                                             : "this sound has no wave feature mapping yet; the knobs are kept but do nothing";
        if (!detailed)
            shapeNote.clear();
        else if (wavesActive && liveTilt)
            shapeNote << ", tilt now " << juce::String(*liveTilt, 1) << " dB/oct";
        titled(g, waveArea, "Shape", shapeNote, reset.getX(), wavesActive);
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
        inner.removeFromBottom(compact ? 0 : 12);
        int count = 0;
        for (const auto& knob : knobs)
            count += knob->isVisible() ? 1 : 0;
        if (count == 0)
            return;
        const auto cell = juce::jmin(180, inner.getWidth() / count);
        inner.removeFromLeft((inner.getWidth() - count * cell) / 2);
        for (auto& knob : knobs)
            if (knob->isVisible())
                knob->setBounds(inner.removeFromLeft(cell).reduced(2, 0));
    }

private:
    Processor& processor;
    alfa::ui::AlfaLookAndFeel& look;
    std::array<std::unique_ptr<ParameterKnob>, 8> knobs;
    juce::TextButton reset{"Reset"};
    juce::Rectangle<int> waveArea;
    bool wavesActive = true, compact = false, detailed = false;
    std::optional<float> liveTilt;
    // A raised panel with its title at the left and a quiet note filling the row up to `right`.
    void titled(juce::Graphics& g, juce::Rectangle<int> area, const juce::String& title, const juce::String& note,
                int right, bool live) const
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
