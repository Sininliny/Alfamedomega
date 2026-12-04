#pragma once
#include "ConsoleWidgets.h"

namespace alfa::tensorhost
{
// The eight wave feature knobs (host wf0-wf7) and, behind an opt-in disclosure, the eight preference
// faders (host pref0-pref7). Both are relative and bipolar: 0 is the loaded sound.
//
// A wave knob asks for a move of one measured descriptor of the output (amo.wave-features/1); the sound
// moves through the tensor space and other features may follow. The two words under each knob name the
// measured direction, not a timbre the knob promises. Preference axes are the user's own learned space
// and have no names, so the faders are numbered.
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
    // Width of the preference column when closed and when open.
    static constexpr int closedPreferenceWidth = 118;
    static int openPreferenceWidth(int total) { return juce::jlimit(300, 380, total * 3 / 10); }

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

        disclosure.setComponentID("wave.preferences");
        disclosure.setClickingTogglesState(true);
        disclosure.setToggleState(processor.uiSettings().getProperty("preferences_open", false),
                                  juce::dontSendNotification);
        disclosure.setTooltip("Show the eight preference faders");
        disclosure.onClick = [this]
        {
            processor.uiSettings().setProperty("preferences_open", disclosure.getToggleState(), nullptr);
            refreshDisclosure();
            if (onLayoutChange)
                onLayoutChange();
        };
        addAndMakeVisible(disclosure);
        for (size_t i = 0; i < faders.size(); ++i)
        {
            auto& fader = faders[i];
            const auto id = "pref" + juce::String(static_cast<int>(i));
            fader.setComponentID("wave." + id);
            fader.setSliderStyle(juce::Slider::LinearVertical);
            fader.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
            fader.setPopupDisplayEnabled(true, true, this);
            fader.setDoubleClickReturnValue(true, 0.0);
            fader.setTooltip("Preference axis " + juce::String(static_cast<int>(i) + 1) +
                             ": moves the sound along your preference space. 0 is the loaded sound.");
            addChildComponent(fader);
            attachments[i] =
                std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(p.parameters(), id, fader);
            fader.textFromValueFunction = [](double v)
            {
                return (v > 0 ? "+" : "") + compactText(v);
            };
            fader.updateText();
        }
        prefReset.setComponentID("wave.preferences.reset");
        prefReset.setTooltip("Return all eight preference faders to the loaded sound");
        prefReset.onClick = [this]
        {
            for (int i = 0; i < 8; ++i)
                processor.setParameterValue("pref" + juce::String(i), 0.0f);
        };
        addChildComponent(prefReset);
        refreshDisclosure();
    }
    bool preferencesOpen() const { return disclosure.getToggleState(); }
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
    // Called when the column width changes, so the editor can lay out again.
    std::function<void()> onLayoutChange;
    // Called at the editor's timer rate with the live spectral slope (dB/oct), if the output is sounding.
    void refresh(std::optional<float> tilt)
    {
        const auto waves = processor.wavesReach.load(), preferences = processor.preferencesReach.load();
        bool moved = false;
        for (int i = 0; i < 8; ++i)
            moved = moved || std::abs(knobs[static_cast<size_t>(i)]->control().getValue()) > 1e-6;
        reset.setEnabled(moved);
        bool prefMoved = false;
        for (const auto& fader : faders)
            prefMoved = prefMoved || std::abs(fader.getValue()) > 1e-6;
        prefReset.setEnabled(prefMoved);
        // The note shows the slope to 0.1 dB/oct, so only a visible change repaints.
        if (tilt)
            tilt = std::round(*tilt * 10.0f) / 10.0f;
        if (waves != wavesActive || preferences != preferencesActive || tilt.has_value() != liveTilt.has_value() ||
            (tilt && std::abs(*tilt - *liveTilt) > 0.05f))
        {
            wavesActive = waves;
            preferencesActive = preferences;
            liveTilt = tilt;
            for (auto& knob : knobs)
            {
                knob->control().getProperties().set(alfa::ui::AlfaLookAndFeel::dimmedProperty, !waves);
                knob->setAlpha(waves ? 1.0f : 0.55f);
                knob->control().repaint();
            }
            for (auto& fader : faders)
            {
                fader.getProperties().set(alfa::ui::AlfaLookAndFeel::dimmedProperty, !preferences);
                fader.repaint();
            }
            repaint();
        }
    }
    void paint(juce::Graphics& g) override
    {
        const auto& t = look.theme();
        namespace visuals = alfa::ui::visuals;
        juce::String shapeNote = wavesActive ? "eight measured features, 0 is the loaded sound"
                                             : "this sound has no wave feature mapping yet; the knobs are kept but do nothing";
        if (wavesActive && liveTilt)
            shapeNote << ", tilt now " << juce::String(*liveTilt, 1) << " dB/oct";
        titled(g, waveArea, "Shape", shapeNote, reset.getX(), wavesActive);
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(9.5f));
        for (size_t i = 0; i < knobs.size() && !compact; ++i)
        {
            // Direction words at the ends of the arc, and the live slope under Tilt.
            const auto cell = knobs[i]->getBounds();
            auto words = juce::Rectangle<int>(cell.getX(), cell.getBottom(), cell.getWidth(), 12);
            g.setColour(t.mod.withAlpha(wavesActive ? 0.9f : 0.5f));
            g.drawText(features[i].lower, words.removeFromLeft(words.getWidth() / 2).withTrimmedRight(4),
                       juce::Justification::centredRight);
            g.setColour(t.accent.withAlpha(wavesActive ? 0.9f : 0.5f));
            g.drawText(features[i].higher, words.withTrimmedLeft(4), juce::Justification::centredLeft);
        }
        titled(g, preferenceArea, "Preferences",
               preferencesOpen() ? (preferencesActive ? "your learned space" : "not read by this sound") : "",
               preferencesOpen() ? prefReset.getX() : preferenceArea.getRight() - 10,
               preferencesActive && preferencesOpen());
        if (!preferencesOpen())
        {
            g.setColour(t.text2);
            g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(10.5f));
            g.drawFittedText(preferencesActive ? "8 faders, hidden" : "8 faders, not read by this sound",
                             preferenceArea.reduced(14, 0).withTrimmedTop(36).withHeight(30),
                             juce::Justification::topLeft, 2);
            return;
        }
        // Zero line across the faders, and each fader's number under it.
        if (faders[0].getHeight() > 0)
        {
            const auto zero = static_cast<double>(faders[0].getY()) + faders[0].getPositionOfValue(0.0);
            g.setColour(visuals::gridColour(t));
            g.drawHorizontalLine(juce::roundToInt(zero), static_cast<float>(faders.front().getX()),
                                 static_cast<float>(faders.back().getRight()));
        }
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(10.0f, true));
        for (size_t i = 0; i < faders.size(); ++i)
        {
            const auto value = faders[i].getValue();
            g.setColour(std::abs(value) < 1e-6 ? t.text2 : weightColour(t, value));
            g.drawText(juce::String(static_cast<int>(i) + 1),
                       faders[i].getBounds().withY(faders[i].getBottom()).withHeight(14),
                       juce::Justification::centred);
        }
    }
    void resized() override
    {
        auto area = getLocalBounds();
        const auto open = preferencesOpen();
        preferenceArea = area.removeFromRight(open ? openPreferenceWidth(getWidth()) : closedPreferenceWidth);
        area.removeFromRight(10);
        waveArea = area;
        // Title row: reset at the right of the shape panel; knobs fill the rest with their direction words.
        auto inner = waveArea.reduced(10, 6);
        auto title = inner.removeFromTop(22);
        reset.setBounds(title.removeFromRight(56).reduced(0, 1));
        inner.removeFromBottom(compact ? 0 : 12);
        const auto cell = inner.getWidth() / 8;
        for (auto& knob : knobs)
            knob->setBounds(inner.removeFromLeft(cell).reduced(2, 0));

        auto prefs = preferenceArea.reduced(10, 6);
        auto prefTitle = prefs.removeFromTop(22);
        if (open)
        {
            disclosure.setButtonText("Hide");
            disclosure.setBounds(prefTitle.removeFromRight(48).reduced(0, 1));
            prefTitle.removeFromRight(4);
            prefReset.setBounds(prefTitle.removeFromRight(52).reduced(0, 1));
            prefs.removeFromTop(4);
            prefs.removeFromBottom(14);
            const auto width = prefs.getWidth() / 8;
            for (auto& fader : faders)
                fader.setBounds(prefs.removeFromLeft(width));
        }
        else
        {
            disclosure.setButtonText("Show");
            disclosure.setBounds(preferenceArea.reduced(12, 0).withTrimmedTop(70).withHeight(24).withWidth(64));
        }
    }

private:
    Processor& processor;
    alfa::ui::AlfaLookAndFeel& look;
    std::array<std::unique_ptr<ParameterKnob>, 8> knobs;
    std::array<juce::Slider, 8> faders;
    std::array<std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment>, 8> attachments;
    juce::TextButton reset{"Reset"}, prefReset{"Reset"}, disclosure{"Show"};
    juce::Rectangle<int> waveArea, preferenceArea;
    bool wavesActive = true, preferencesActive = true, compact = false;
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
    void refreshDisclosure()
    {
        const auto open = disclosure.getToggleState();
        for (auto& fader : faders)
            fader.setVisible(open);
        prefReset.setVisible(open);
        resized();
        repaint();
    }
};
} // namespace alfa::tensorhost
