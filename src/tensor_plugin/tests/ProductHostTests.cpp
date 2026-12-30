#include "ElementViews.h"
#include "FactoryPrograms.h"
#include "TensorEditor.h"
#include "TensorProcessor.h"
#include "alfa/ui/Theme.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <nlohmann/json.hpp>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace
{
using JSON = nlohmann::json;
using alfa::tensorhost::Processor;

juce::String factory(const char* id)
{
    for (const auto& entry : alfa::tensorhost::factoryPrograms())
        if (entry.id == id)
            return juce::String(entry.document);
    throw std::runtime_error("Required authored fixture is unavailable");
}

JSON sineFixture()
{
    auto document = JSON::parse(Processor::referenceDocument(0).toStdString());
    document["tensors"]["parameters"]["values"] = {400., .2};
    document["tensors"]["routing"] = {{"axes", {"coefficient"}}, {"shape", {0}}, {"values", JSON::array()}};
    document["projections"] = JSON::array();
    document["budget"]["routing_elements"] = 0;
    document["budget"]["projection_terms"] = 0;
    document["budget"]["stored_tensor_elements"] = 3;
    return document;
}

JSON fanoutFixture()
{
    auto document = sineFixture();
    constexpr std::size_t middle = 128;
    document["tensors"]["parameters"]["values"][1] = 0;
    std::vector<double> first(middle * 8, .001), second(2 * middle, 0.);
    for (std::size_t source = 0; source < middle; ++source)
        second[middle + source] = 1.;
    const auto layer = [](std::size_t sources, std::size_t destinations, std::vector<double> weights)
    {
        return JSON{{"values", std::vector<double>(sources, 0.)},
                    {"ranges", std::vector<std::array<double, 2>>(sources, {-1., 1.})},
                    {"matrix",
                     {{"axes", {"destination", "source"}},
                      {"shape", {destinations, sources}},
                      {"values", std::move(weights)}}}};
    };
    document["control_layers"] =
        JSON::array({layer(8, middle, std::move(first)), layer(middle, 2, std::move(second))});
    document["budget"]["stored_tensor_elements"] = 3 + 8 + middle * 8 + middle + 2 * middle;
    return document;
}

void render(Processor& processor, juce::AudioBuffer<float>& audio, juce::MidiBuffer& midi)
{
    processor.processBlock(audio, midi);
    midi.clear();
    for (int channel = 0; channel < audio.getNumChannels(); ++channel)
        for (int sample = 0; sample < audio.getNumSamples(); ++sample)
            REQUIRE(std::isfinite(audio.getSample(channel, sample)));
}

void fill(juce::AudioBuffer<float>& audio, float value)
{
    for (int channel = 0; channel < audio.getNumChannels(); ++channel)
        for (int sample = 0; sample < audio.getNumSamples(); ++sample)
            audio.setSample(channel, sample, value);
}
} // namespace

TEST_CASE("Product host exposes stable X parameter IDs with functional large tensor fanout",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 256);
    juce::String error;
    REQUIRE(processor.loadJSON(juce::String(fanoutFixture().dump()), error));
    juce::AudioBuffer<float> audio(2, 256);
    juce::MidiBuffer midi;
    audio.clear();
    render(processor, audio, midi);
    CHECK(audio.getMagnitude(0, 256) == 0);
    for (int coordinate = 0; coordinate < 8; ++coordinate)
    {
        const auto id = "x" + juce::String(coordinate);
        REQUIRE(processor.parameters().getParameter(id) != nullptr);
        const auto range = processor.parameters().getParameter(id)->getNormalisableRange();
        CHECK(range.start == -1);
        CHECK(range.end == 1);
        for (int previous = 0; previous < 8; ++previous)
            processor.setParameterValue("x" + juce::String(previous), 0);
        processor.setParameterValue(id, 1);
        audio.clear();
        render(processor, audio, midi);
        CHECK(audio.getMagnitude(0, 256) > .1f);
        CHECK(processor.xControls[static_cast<std::size_t>(coordinate)].load() == 1);
        const auto snapshot = JSON::parse(processor.document().toStdString());
        CHECK(snapshot["control_layers"][0]["values"][static_cast<size_t>(coordinate)] == 1);
        CHECK(snapshot["control_layers"][1]["values"].size() == 128);
    }
    CHECK(processor.failures.load() == 0);
}

TEST_CASE("Product parameter edits preserve running phase and locks refuse unauthorized replacement",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor edited, reference;
    edited.prepareToPlay(48000, 32);
    reference.prepareToPlay(48000, 32);
    const auto fixture = juce::String(sineFixture().dump());
    juce::String error;
    REQUIRE(edited.loadJSON(fixture, error));
    REQUIRE(reference.loadJSON(fixture, error));
    juce::AudioBuffer<float> actual(2, 32), expected(2, 32);
    juce::MidiBuffer midi;
    actual.clear();
    expected.clear();
    render(edited, actual, midi);
    render(reference, expected, midi);
    REQUIRE(edited.editTensorParameter(1, .3f, error));
    actual.clear();
    expected.clear();
    render(edited, actual, midi);
    render(reference, expected, midi);
    for (int sample = 0; sample < 32; ++sample)
        CHECK(actual.getSample(0, sample) ==
              Catch::Approx(expected.getSample(0, sample) * 1.5f).margin(.000001));
    REQUIRE(edited.setParameterLock(1, true, error));
    const auto locked = edited.document();
    CHECK_FALSE(edited.editTensorParameter(1, .7f, error));
    CHECK(edited.document() == locked);
    auto replacement = sineFixture();
    replacement["tensors"]["parameters"]["values"][1] = .8;
    REQUIRE(edited.loadPresetJSON(juce::String(replacement.dump()), error));
    CHECK(JSON::parse(edited.document().toStdString())["tensors"]["parameters"]["values"][1].get<float>() ==
          Catch::Approx(.3));
    replacement["instances"][0]["clock"]["period_samples"] = 2;
    CHECK_FALSE(edited.loadPresetJSON(juce::String(replacement.dump()), error));
    CHECK(edited.failures.load() == 0);
}

TEST_CASE("Product MIDI plays two actual voices and respects sustain release and panic",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 256);
    juce::String error;
    REQUIRE(processor.loadPresetJSON(factory("harmonic-field"), error));
    juce::AudioBuffer<float> audio(2, 256);
    juce::MidiBuffer midi;
    midi.addEvent(juce::MidiMessage::noteOn(1, 69, .8f), 0);
    midi.addEvent(juce::MidiMessage::noteOn(1, 72, .6f), 0);
    std::array<std::complex<double>, 2> tones{};
    const std::array<double, 2> frequencies{440., juce::MidiMessage::getMidiNoteInHertz(72)};
    constexpr int measuredFrames = 8192;
    int measured = 0;
    for (int block = 0; block < 48; ++block)
    {
        audio.clear();
        render(processor, audio, midi);
        if (block < 16)
            continue;
        for (int sample = 0; sample < 256; ++sample, ++measured)
            for (std::size_t tone = 0; tone < tones.size(); ++tone)
                tones[tone] += static_cast<double>(audio.getSample(0, sample)) *
                               std::exp(std::complex<double>(0, -2 * std::numbers::pi * frequencies[tone] *
                                                                    measured / 48000));
    }
    REQUIRE(measured == measuredFrames);
    for (const auto& tone : tones)
        CHECK(std::abs(tone) / measuredFrames > .0001);
    CHECK(processor.activeNotes.load() == 2);
    midi.addEvent(juce::MidiMessage::controllerEvent(1, 64, 127), 0);
    midi.addEvent(juce::MidiMessage::noteOff(1, 69), 1);
    audio.clear();
    render(processor, audio, midi);
    CHECK(processor.activeNotes.load() == 2);
    midi.addEvent(juce::MidiMessage::controllerEvent(1, 64, 0), 0);
    audio.clear();
    render(processor, audio, midi);
    CHECK(processor.activeNotes.load() == 1);
    midi.addEvent(juce::MidiMessage::noteOff(1, 72), 0);
    audio.clear();
    render(processor, audio, midi);
    CHECK(processor.activeNotes.load() == 0);
    CHECK(processor.getTailLengthSeconds() > 0);
    processor.requestPanic();
    audio.clear();
    render(processor, audio, midi);
    CHECK(audio.getMagnitude(0, 256) == 0);
    CHECK(processor.activeNotes.load() == 0);
    CHECK(processor.failures.load() == 0);
}

TEST_CASE("Product FX gain mix and bypass act on native audio without losing host state",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 4096);
    juce::String error;
    REQUIRE(processor.loadPresetJSON(factory("stereo-field"), error));
    juce::AudioBuffer<float> audio(2, 4096);
    juce::MidiBuffer midi;
    processor.setParameterValue("input_gain", -6);
    fill(audio, .4f);
    render(processor, audio, midi);
    CHECK(audio.getSample(0, 4095) ==
          Catch::Approx(.4f * juce::Decibels::decibelsToGain(-6.f)).margin(.00001));
    processor.setParameterValue("mix", 0);
    fill(audio, .4f);
    render(processor, audio, midi);
    CHECK(audio.getSample(0, 4095) == Catch::Approx(.4).margin(.00001));
    processor.setParameterValue("output_gain", -6);
    fill(audio, .4f);
    render(processor, audio, midi);
    CHECK(audio.getSample(0, 4095) ==
          Catch::Approx(.4f * juce::Decibels::decibelsToGain(-6.f)).margin(.00001));
    processor.setParameterValue("bypass", 1);
    fill(audio, .4f);
    render(processor, audio, midi);
    CHECK(audio.getSample(0, 4095) == Catch::Approx(.4).margin(.00001));
    processor.setParameterValue("x7", .375f);
    processor.uiSettings().setProperty("scale", 1.4, nullptr);
    processor.uiSettings().setProperty("presetFolder", "fixture-user-library", nullptr);
    juce::MemoryBlock state;
    processor.getStateInformation(state);
    Processor restored;
    restored.prepareToPlay(48000, 4096);
    restored.setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    for (const auto* id : {"input_gain", "output_gain", "mix", "bypass", "mode", "x7"})
        CHECK(restored.parameters().getRawParameterValue(id)->load() ==
              Catch::Approx(processor.parameters().getRawParameterValue(id)->load()).margin(.00001));
    CHECK(static_cast<double>(restored.uiSettings().getProperty("scale")) == Catch::Approx(1.4));
    CHECK(restored.uiSettings().getProperty("presetFolder").toString() == "fixture-user-library");
    fill(audio, .4f);
    render(restored, audio, midi);
    CHECK(audio.getSample(0, 4095) == Catch::Approx(.4).margin(.00001));
    CHECK(restored.failures.load() == 0);
}

TEST_CASE("Malformed product control layers refuse replacement and retain active sound",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 256);
    const auto good = fanoutFixture();
    juce::String error;
    REQUIRE(processor.loadJSON(juce::String(good.dump()), error));
    processor.setParameterValue("x0", 1);
    juce::AudioBuffer<float> audio(2, 256);
    juce::MidiBuffer midi;
    audio.clear();
    render(processor, audio, midi);
    const auto retained = processor.document();
    const auto revision = processor.programRevision.load();
    std::vector<JSON> malformed;
    auto changed = good;
    changed["control_layers"][0]["matrix"]["shape"] = {127, 8};
    malformed.push_back(changed);
    changed = good;
    changed["control_layers"][0]["matrix"]["axes"] = {"source", "destination"};
    malformed.push_back(changed);
    changed = good;
    changed["control_layers"][0]["ranges"][0] = {1., -1.};
    malformed.push_back(changed);
    changed = good;
    changed["control_layers"][0]["values"][0] = 2.;
    malformed.push_back(changed);
    changed = good;
    changed["budget"]["stored_tensor_elements"] = 3;
    malformed.push_back(changed);
    changed = good;
    changed["control_layers"][0]["labels"] = {"Only one"};
    malformed.push_back(changed);
    changed = good;
    changed["control_layers"][0]["labels"] = std::vector<int>(8, 1);
    malformed.push_back(changed);
    changed = good;
    changed["control_layers"][0]["ranking"] = {{"model", "m"}, {"importance", std::vector<double>(7, 1.)}};
    malformed.push_back(changed);
    changed = good;
    changed["control_layers"] = JSON::object();
    changed["control_layers"]["invalid"] = true;
    malformed.push_back(changed);
    for (const auto& candidate : malformed)
    {
        CHECK_FALSE(processor.loadJSON(juce::String(candidate.dump()), error));
        CHECK(error.isNotEmpty());
        CHECK(processor.document() == retained);
        CHECK(processor.programRevision.load() == revision);
        audio.clear();
        render(processor, audio, midi);
        CHECK(audio.getMagnitude(0, 256) > .1f);
    }
    CHECK(processor.failures.load() == 0);
}

TEST_CASE("Configuration undo and redo retain held notes and continuous oscillator phase",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor edited, reference;
    edited.prepareToPlay(48000, 32);
    reference.prepareToPlay(48000, 32);
    juce::String error;
    const auto fixture = juce::String(sineFixture().dump());
    REQUIRE(edited.loadJSON(fixture, error));
    REQUIRE(reference.loadJSON(fixture, error));
    juce::AudioBuffer<float> actual(2, 32), expected(2, 32);
    const auto compare = [&](float ratio, bool noteOn)
    {
        juce::MidiBuffer first, second;
        if (noteOn)
        {
            first.addEvent(juce::MidiMessage::noteOn(1, 69, .8f), 0);
            second.addEvent(juce::MidiMessage::noteOn(1, 69, .8f), 0);
        }
        actual.clear();
        expected.clear();
        render(edited, actual, first);
        render(reference, expected, second);
        for (int sample = 0; sample < 32; ++sample)
            CHECK(actual.getSample(0, sample) ==
                  Catch::Approx(expected.getSample(0, sample) * ratio).margin(.000001));
        CHECK(edited.activeNotes.load() == 1);
    };
    compare(1, true);
    REQUIRE(edited.editTensorParameter(1, .3f, error));
    compare(1.5f, false);
    REQUIRE(edited.undoManager().canUndo());
    REQUIRE(edited.undoManager().undo());
    compare(1, false);
    REQUIRE(edited.undoManager().canRedo());
    REQUIRE(edited.undoManager().redo());
    compare(1.5f, false);
    const auto retained = edited.document();
    const auto revision = edited.programRevision.load();
    CHECK_FALSE(edited.editTensorParameter(9999, .7f, error));
    CHECK_FALSE(edited.editConfigurationJSON("{invalid", error));
    CHECK(edited.document() == retained);
    CHECK(edited.programRevision.load() == revision);
    REQUIRE(edited.undoManager().undo());
    compare(1, false);
    CHECK(edited.failures.load() == 0);
}

TEST_CASE("Custom interface theme survives editor construction reopen and host restore",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    auto custom = alfa::ui::Theme::builtIn("graphite");
    custom.name = "User fixture theme";
    custom.accent = juce::Colour(0xff12abcd);
    const auto serialized = custom.toJson();
    processor.uiSettings().setProperty("theme", "graphite", nullptr);
    processor.uiSettings().setProperty("custom_theme", serialized, nullptr);
    const auto reopen = [&](Processor& owner)
    {
        std::unique_ptr<juce::AudioProcessorEditor> editor(owner.createEditor());
        REQUIRE(editor != nullptr);
        juce::MessageManager::getInstance()->runDispatchLoopUntil(20);
        CHECK(owner.uiSettings().getProperty("custom_theme").toString() == serialized);
        CHECK(alfa::ui::Theme::fromJson(owner.uiSettings().getProperty("custom_theme").toString()).accent ==
              custom.accent);
    };
    reopen(processor);
    reopen(processor);
    juce::MemoryBlock state;
    processor.getStateInformation(state);
    Processor restored;
    restored.setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    reopen(restored);
}

TEST_CASE("Mix, input gain and bypass changes ramp instead of stepping", "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 4096);
    juce::String error;
    REQUIRE(processor.loadPresetJSON(factory("stereo-field"), error));
    juce::AudioBuffer<float> audio(2, 4096);
    juce::MidiBuffer midi;
    // A nearly silent wet path against a constant dry input: every switch is a 0.4 jump
    // unless the processor ramps it.
    processor.setParameterValue("input_gain", -60);
    const auto largestStep = [&](float& previous)
    {
        fill(audio, .4f);
        render(processor, audio, midi);
        float step = 0;
        for (int i = 0; i < audio.getNumSamples(); ++i)
        {
            step = std::max(step, std::abs(audio.getSample(0, i) - previous));
            previous = audio.getSample(0, i);
        }
        return step;
    };
    float previous = 0;
    largestStep(previous);
    REQUIRE(previous == Catch::Approx(.0004).margin(.00001));
    processor.setParameterValue("mix", 0);
    CHECK(largestStep(previous) < .01f);
    CHECK(previous == Catch::Approx(.4).margin(.00001));
    processor.setParameterValue("mix", 1);
    largestStep(previous);
    CHECK(previous == Catch::Approx(.0004).margin(.00001));
    processor.setParameterValue("bypass", 1);
    CHECK(largestStep(previous) < .01f);
    CHECK(previous == .4f);
    processor.setParameterValue("bypass", 0);
    CHECK(largestStep(previous) < .01f);
    processor.setParameterValue("input_gain", 0);
    CHECK(largestStep(previous) < .01f);
    CHECK(previous == Catch::Approx(.4).margin(.00001));
    CHECK(processor.failures.load() == 0);
}

TEST_CASE("Host bypass parameter is the functional APVTS bypass object", "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    REQUIRE(processor.getBypassParameter() != nullptr);
    CHECK(processor.getBypassParameter() == processor.parameters().getParameter("bypass"));
    processor.getBypassParameter()->setValueNotifyingHost(1);
    CHECK(processor.parameters().getRawParameterValue("bypass")->load() == 1);
    processor.setParameterValue("bypass", 0);
    CHECK(processor.getBypassParameter()->getValue() == 0);
}

TEST_CASE("Indexed X host controls never implicitly populate the preference tensor", "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    auto fixture = sineFixture();
    fixture["tensors"]["routing"] = {
        {"axes", {"coefficient"}}, {"shape", {5}}, {"values", {1., 1., 1., 1., 1.}}};
    for (int source = 0; source < 5; ++source)
        fixture["projections"].push_back({{"source", "user_preference"},
                                          {"source_element", source},
                                          {"parameter_element", 1},
                                          {"weights", "routing"},
                                          {"weight_element", source},
                                          {"missing_source", "reject"}});
    fixture["budget"]["routing_elements"] = 5;
    fixture["budget"]["projection_terms"] = 5;
    fixture["budget"]["stored_tensor_elements"] = 8;
    Processor changed, reference;
    changed.prepareToPlay(48000, 128);
    reference.prepareToPlay(48000, 128);
    juce::String error;
    REQUIRE(changed.loadJSON(juce::String(fixture.dump()), error));
    REQUIRE(reference.loadJSON(juce::String(fixture.dump()), error));
    juce::AudioBuffer<float> actual(2, 128), expected(2, 128);
    juce::MidiBuffer midi;
    for (int coordinate = 0; coordinate < 8; ++coordinate)
    {
        changed.setParameterValue("x" + juce::String(coordinate), 1);
        actual.clear();
        expected.clear();
        render(changed, actual, midi);
        render(reference, expected, midi);
        for (int sample = 0; sample < 128; ++sample)
            CHECK(actual.getSample(0, sample) ==
                  Catch::Approx(expected.getSample(0, sample)).margin(.000001));
    }
    CHECK(changed.failures.load() == 0);
}

TEST_CASE("Complexity X controls of an imported sound start silent and move a held note",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    // Written by wav_to_preset.py: slow oscillators at depth 0, turned up by X controls.
    const auto text = juce::File(juce::String(ALFA_SOURCE_DIR))
                          .getChildFile("src/tensor_plugin/tests/data/wav-import/sine_fm_complexity.amo.json")
                          .loadFileAsString();
    auto still = JSON::parse(text.toStdString());
    const auto knobs = static_cast<int>(still.at("control_layers")[0].at("values").size());
    REQUIRE(knobs >= 1);
    still.erase("control_layers");
    // One held note, 1.6 seconds at 48 kHz, that begins after `rest` seconds with `turned` knobs all
    // the way up.
    const auto play = [](const juce::String& document, const std::vector<int>& turned, double rest = 0)
    {
        Processor processor;
        processor.prepareToPlay(48000, 480);
        juce::String error;
        const bool loaded = processor.loadJSON(document, error);
        INFO(error.toStdString());
        REQUIRE(loaded);
        for (int knob : turned)
            processor.setParameterValue("x" + juce::String(knob), 1);
        juce::AudioBuffer<float> audio(2, 480);
        juce::MidiBuffer midi;
        for (int block = 0; block < static_cast<int>(rest * 100); ++block)
        {
            audio.clear();
            render(processor, audio, midi);
        }
        midi.addEvent(juce::MidiMessage::noteOn(1, 60, .8f), 0);
        std::vector<float> samples;
        for (int block = 0; block < 160; ++block)
        {
            audio.clear();
            render(processor, audio, midi);
            samples.insert(samples.end(), audio.getReadPointer(0), audio.getReadPointer(0) + 480);
        }
        CHECK(processor.failures.load() == 0);
        return samples;
    };
    const auto original = play(juce::String(still.dump()), {});
    const auto power = [](const std::vector<float>& samples)
    {
        return std::inner_product(samples.begin(), samples.end(), samples.begin(), 0.);
    };
    REQUIRE(power(original) > 1e-3);
    CHECK(play(text, {}) == original);
    // Early change starts with the note; late change leaves its first 0.8 seconds alone. Both follow
    // the note, wherever it begins.
    REQUIRE(still.at("controls").at("banks").at("D")[0].at("name") == "early_change");
    REQUIRE(still.at("controls").at("banks").at("D")[1].at("name") == "late_change");
    for (double rest : {0., .37})
    {
        const auto plain = play(text, {}, rest), early = play(text, {0}, rest), late = play(text, {1}, rest);
        const auto distance = [&](const std::vector<float>& moved, double from, double to)
        {
            double sum = 0;
            for (auto i = static_cast<std::size_t>(from * 48000); i < static_cast<std::size_t>(to * 48000);
                 ++i)
                sum += (moved[i] - plain[i]) * (moved[i] - plain[i]);
            return sum;
        };
        CHECK(distance(early, 0, .8) > .1 * power(plain));
        CHECK(distance(late, 0, .79) == 0);
        CHECK(distance(late, .8, 1.6) > .03 * power(plain));
    }
    std::vector<int> all(static_cast<std::size_t>(knobs));
    std::iota(all.begin(), all.end(), 0);
    for (const auto& turned :
         {std::vector<int>{0}, all}) // all knobs together share oscillators; their depths stay in range
    {
        auto moved = play(text, turned);
        CHECK(power(moved) < 4 * power(original));
        for (std::size_t i = 0; i < moved.size(); ++i)
            moved[i] -= original[i];
        CHECK(power(moved) > .01 * power(original));
    }
}

namespace
{
JSON importedSound()
{
    return JSON::parse(
        juce::File(juce::String(ALFA_SOURCE_DIR))
            .getChildFile("src/tensor_plugin/tests/data/wav-import/sine_fm_complexity.amo.json")
            .loadFileAsString()
            .toStdString());
}

// The sound with one record of a measured bank written into its tensors by hand, `amount` of the way,
// each voice along the direction of its own note.
JSON turnedByHand(JSON sound, const char* bank, size_t record, double amount, const std::vector<int>& notes)
{
    const auto controls = sound.at("controls");
    sound.erase("controls");
    const auto& directions = controls.at("banks").at(bank).at(record).at("directions");
    const auto anchors = controls.at("anchors").get<std::vector<double>>();
    for (size_t voice = 0; voice < notes.size(); ++voice)
    {
        size_t from = 0;
        while (from + 2 < anchors.size() && anchors[from + 1] <= notes[voice])
            ++from;
        const auto blend =
            std::clamp((notes[voice] - anchors[from]) / (anchors[from + 1] - anchors[from]), 0., 1.);
        for (size_t i = 0; i < controls.at("coordinates").size(); ++i)
        {
            const auto& c = controls["coordinates"][i];
            const auto move = amount * ((1 - blend) * directions[from][i].get<double>() +
                                        blend * directions[from + 1][i].get<double>());
            if (move == 0)
                continue;
            const auto tensor = c.at("tensor").get<std::string>();
            auto& value =
                sound["tensors"][tensor]["values"]
                     [voice * controls["voice_stride"][tensor].get<size_t>() + c["index"].get<size_t>()];
            const auto x = value.get<double>();
            value = std::clamp(c["log"].get<bool>() ? x * std::exp(move) : x + move,
                               std::min(x, c["min"].get<double>()), std::max(x, c["max"].get<double>()));
        }
    }
    return sound;
}

// Half a second of `notes`, struck 100 samples into a block.
std::vector<float> chord(Processor& processor, const std::vector<int>& notes)
{
    juce::AudioBuffer<float> audio(2, 480);
    juce::MidiBuffer midi;
    for (int note : notes)
        midi.addEvent(juce::MidiMessage::noteOn(1, note, .8f), 100);
    std::vector<float> samples;
    for (int block = 0; block < 50; ++block)
    {
        audio.clear();
        render(processor, audio, midi);
        samples.insert(samples.end(), audio.getReadPointer(0), audio.getReadPointer(0) + 480);
    }
    CHECK(processor.failures.load() == 0);
    return samples;
}

double furthest(const std::vector<float>& a, const std::vector<float>& b)
{
    double result = 0;
    for (size_t i = 0; i < a.size(); ++i)
        result = std::max(result, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return result;
}
} // namespace

TEST_CASE("Novelty and saturation knobs turn every voice along the directions measured for its note",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    const auto sound = importedSound();
    // Bank A is numbered; Bank C answers by kind.
    REQUIRE(sound.at("controls").at("banks").at("A").size() >= 1);
    REQUIRE(sound.at("controls").at("banks").at("C").at(0).at("name") == "texture");
    const auto play = [](const JSON& document, const std::vector<int>& notes, const juce::String& knob = {},
                         float value = 0)
    {
        Processor processor;
        processor.prepareToPlay(48000, 480);
        juce::String error;
        REQUIRE(processor.loadJSON(juce::String(document.dump()), error));
        if (knob.isNotEmpty())
            processor.setParameterValue(knob, value);
        return chord(processor, notes);
    };
    auto plain = sound;
    plain.erase("controls");
    // On a measured note, between two, beyond the last, and two voices with different notes.
    for (const auto& notes : {std::vector<int>{60}, {66}, {91}, {41, 72}})
    {
        const auto original = play(plain, notes);
        CHECK(play(sound, notes) == original);
        const auto novel = play(sound, notes, "nv0", 1);
        CHECK(furthest(novel, original) > .001);
        CHECK(furthest(novel, play(turnedByHand(sound, "A", 0, 1, notes), notes)) < 1e-5);
        CHECK(furthest(play(sound, notes, "nv0", -.5f),
                       play(turnedByHand(sound, "A", 0, -.5, notes), notes)) < 1e-5);
        CHECK(furthest(play(sound, notes, "ts3", .7f), play(turnedByHand(sound, "C", 0, .7, notes), notes)) <
              1e-5);
        CHECK(play(sound, notes, "ts0", 1) == original); // this sound has no density knob
    }
}

TEST_CASE("Measured knobs stay with their sound", "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    const auto text = juce::String(importedSound().dump());
    const auto value = [](Processor& p, const char* id)
    {
        return p.parameters().getRawParameterValue(id)->load();
    };
    Processor processor;
    processor.prepareToPlay(48000, 480);
    juce::String error;
    REQUIRE(processor.loadJSON(text, error));
    processor.setParameterValue("nv0", -.5f);
    processor.setParameterValue("ts3", .25f);
    const auto saved = processor.document();
    juce::MemoryBlock session;
    processor.getStateInformation(session);
    // A change of sample rate and a panic keep them; another sound starts at its own zero.
    processor.prepareToPlay(44100, 480);
    processor.requestPanic();
    CHECK(value(processor, "nv0") == Catch::Approx(-.5));
    REQUIRE(processor.loadJSON(juce::String(sineFixture().dump()), error));
    CHECK(value(processor, "nv0") == 0);
    CHECK(value(processor, "ts3") == 0);
    // A saved sound and a saved session bring them back.
    REQUIRE(processor.loadJSON(saved, error));
    CHECK(value(processor, "nv0") == Catch::Approx(-.5));
    CHECK(value(processor, "ts3") == Catch::Approx(.25));
    Processor reopened;
    reopened.setParameterValue("nv5", 1);
    reopened.setStateInformation(session.getData(), static_cast<int>(session.getSize()));
    CHECK(value(reopened, "nv0") == Catch::Approx(-.5));
    CHECK(value(reopened, "ts3") == Catch::Approx(.25));
    CHECK(value(reopened, "nv5") == 0);
    // Every knob at its ends together still plays (render() requires finite samples).
    for (float end : {-1.f, 1.f})
    {
        for (int i = 0; i < 8; ++i)
            processor.setParameterValue("nv" + juce::String(i), end);
        for (int i = 0; i < 4; ++i)
            processor.setParameterValue("ts" + juce::String(i), 1);
        chord(processor, {30, 60, 100});
    }
    // An edit while a note is held keeps the note's own direction.
    REQUIRE(processor.editTensorParameter(8, .5, error));
    chord(processor, {});
    const auto refuses = [&](auto&& change)
    {
        auto wrong = importedSound();
        change(wrong["controls"]);
        CHECK_FALSE(processor.loadJSON(juce::String(wrong.dump()), error));
        CHECK(error.isNotEmpty());
    };
    refuses([](JSON& c) { c["schema"] = "amo.controls/2"; });
    refuses([](JSON& c) { c["voices"] = 7; });
    refuses([](JSON& c) { c["coordinates"][0]["index"] = 100000; });
    refuses([](JSON& c) { c["coordinates"][0]["tensor"] = "state"; });
    refuses([](JSON& c) { c["anchors"][1] = c["anchors"][0]; });
    refuses([](JSON& c) { c["banks"]["A"][0]["directions"].erase(0); });
    refuses([](JSON& c) { c["banks"]["C"][0]["directions"][2].push_back(0.); });
}

TEST_CASE("The shape row shows the measured banks of a sound", "[tensor-host][product][ui-loop]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 256);
    juce::String error;
    REQUIRE(processor.loadJSON(juce::String(importedSound().dump()), error));
    std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
    auto* console = dynamic_cast<alfa::tensorhost::Editor*>(editor.get());
    REQUIRE(console != nullptr);
    console->snapshotView(0);
    alfa::tensorhost::WaveControls* row = nullptr;
    for (auto* child : console->getChildren())
        if (auto* found = dynamic_cast<alfa::tensorhost::WaveControls*>(child))
            row = found;
    REQUIRE(row != nullptr);
    CHECK(row->isVisible());
    const auto visible = [&](const char* id)
    {
        return row->findChildWithID(id)->isVisible();
    };
    const auto choose = [&](int bank)
    {
        auto* button = dynamic_cast<juce::Button*>(row->findChildWithID("wave.bank" + juce::String(bank)));
        REQUIRE(button != nullptr);
        CHECK(button->isVisible());
        button->setToggleState(true, juce::sendNotificationSync);
    };
    choose(1);
    CHECK(visible("wave.nv0"));
    CHECK_FALSE(visible("wave.nv1"));
    CHECK_FALSE(visible("wave.wf1"));
    auto* knob = dynamic_cast<alfa::tensorhost::ParameterKnob*>(row->findChildWithID("wave.nv0"));
    CHECK(knob->title().getText() == "FM depth");
    knob->control().setValue(.5, juce::sendNotificationSync);
    choose(2);
    CHECK(visible("wave.ts3"));
    CHECK_FALSE(visible("wave.ts0"));
    CHECK_FALSE(visible("wave.nv0"));
    CHECK(processor.parameters().getRawParameterValue("nv0")->load() == Catch::Approx(.5));
    using alfa::tensorhost::WaveControls;
    CHECK(WaveControls::shortName("envelope to partial-1-amplitude + -envelope to partial-3-amplitude") ==
          "Partial 2 level +");
    CHECK(WaveControls::shortName("mode-0-frequency ratio") == "Mode 1 pitch");
    CHECK(WaveControls::shortName("mode-2 T60 (modal_rotation.v1)") == "Mode 3 T60");
    CHECK(WaveControls::shortName("cutoff Hz (biquad_lowpass)") == "Cutoff");
}

TEST_CASE("Wave feature knobs drive the linear fallback matrix of a sound without a compiler model",
          "[tensor-host][product]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    auto fixture = sineFixture();
    std::vector<double> matrix(2 * 8, 0.);
    matrix[1 * 8 + 0] = .1; // wave knob 0 (tilt) raises the amplitude parameter by .1 at full turn
    fixture["wave_features"] = {
        {"schema", "amo.wave-features/1"},
        {"descriptors", {"tilt", "attack", "sustain", "tail", "noisiness", "roughness", "motion", "width"}},
        {"matrix", {{"axes", {"destination", "source"}}, {"shape", {2, 8}}, {"values", matrix}}}};
    fixture["budget"]["stored_tensor_elements"] = 3 + 16;
    Processor turned, reference;
    turned.prepareToPlay(48000, 32);
    reference.prepareToPlay(48000, 32);
    juce::String error;
    REQUIRE(turned.loadJSON(juce::String(fixture.dump()), error));
    REQUIRE(reference.loadJSON(juce::String(fixture.dump()), error));
    turned.setParameterValue("wf0", 1);
    juce::AudioBuffer<float> actual(2, 32), expected(2, 32);
    juce::MidiBuffer midi;
    for (int block = 0; block < 2; ++block)
    {
        actual.clear();
        expected.clear();
        render(turned, actual, midi);
        render(reference, expected, midi);
    }
    for (int sample = 0; sample < 32; ++sample)
        CHECK(actual.getSample(0, sample) ==
              Catch::Approx(expected.getSample(0, sample) * 1.5f).margin(.000001));
    CHECK(turned.failures.load() == 0);
    // The editor dims the knobs of a sound that does not read them; this one reads them.
    CHECK(turned.wavesReach.load());
    Processor plain;
    plain.prepareToPlay(48000, 32);
    REQUIRE(plain.loadJSON(juce::String(sineFixture().dump()), error));
    CHECK_FALSE(plain.wavesReach.load());
    auto wrong = fixture;
    wrong["wave_features"]["matrix"]["shape"] = {2, 7};
    CHECK_FALSE(turned.loadJSON(juce::String(wrong.dump()), error));
    wrong = fixture;
    wrong["wave_features"]["schema"] = "amo.wave-features/2";
    CHECK_FALSE(turned.loadJSON(juce::String(wrong.dump()), error));
}

TEST_CASE("Precision tier switches execute real notes and restore the same tensor coordinates",
          "[tensor-host][product][precision]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 256);
    juce::String error;
    REQUIRE(processor.loadPresetJSON(factory("harmonic-field"), error));
    const auto original = JSON::parse(processor.document().toStdString());
    REQUIRE(processor.setTier("Pro", error));
    juce::AudioBuffer<float> audio(2, 256);
    juce::MidiBuffer midi;
    midi.addEvent(juce::MidiMessage::noteOn(1, 69, .8f), 0);
    float peak = 0;
    for (int block = 0; block < 12; ++block)
    {
        audio.clear();
        render(processor, audio, midi);
        peak = std::max(peak, audio.getMagnitude(0, 256));
    }
    CHECK(peak > .0001f);
    CHECK(processor.scalarBytes() == 8);
    CHECK(processor.inspection().contains("float64"));
    // The sound's own capacity budget is retained and reported next to what the sound uses.
    CHECK(processor.inspection().contains("Used / budget: primitives"));
    CHECK(processor.inspection().contains("Budget source: the loaded sound"));
    const auto pro = JSON::parse(processor.document().toStdString());
    CHECK(pro["budget"]["state_elements"] == original["budget"]["state_elements"]);
    CHECK(pro["budget"]["active_primitives"] == original["budget"]["active_primitives"]);
    CHECK(pro["tier"] == "Pro");
    CHECK(pro["scalar_type"] == "float64");
    for (const auto* name : {"activation", "parameters", "routing", "modulation"})
        CHECK(pro["tensors"][name]["shape"] == original["tensors"][name]["shape"]);
    juce::MemoryBlock state;
    processor.getStateInformation(state);
    Processor restored;
    restored.prepareToPlay(48000, 256);
    restored.setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    audio.clear();
    render(restored, audio, midi);
    CHECK(restored.scalarBytes() == 8);
    CHECK(JSON::parse(restored.document().toStdString())["tier"] == "Pro");
    REQUIRE(processor.setTier("Lite", error));
    audio.clear();
    render(processor, audio, midi);
    CHECK(processor.scalarBytes() == 4);
    const auto lite = JSON::parse(processor.document().toStdString());
    for (const auto* name : {"activation", "parameters", "routing", "modulation"})
        CHECK(lite["tensors"][name]["shape"] == pro["tensors"][name]["shape"]);
    const auto retained = processor.document();
    CHECK_FALSE(processor.setTier("Unspecified", error));
    CHECK(processor.document() == retained);
    CHECK(processor.scalarBytes() == 4);
    CHECK(processor.failures.load() == 0);
}

TEST_CASE("Double raw parameter edits retain precision and inadequate boundary memory refuses replacement",
          "[tensor-host][product][precision]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 128);
    juce::String error;
    REQUIRE(processor.loadJSON(juce::String(sineFixture().dump()), error));
    REQUIRE(processor.setTier("Pro", error));
    constexpr double frequency = 400.123456789011;
    REQUIRE(processor.editTensorParameter(0, frequency, error));
    auto document = JSON::parse(processor.document().toStdString());
    CHECK(document["tensors"]["parameters"]["values"][0].get<double>() == frequency);
    CHECK(document["tensors"]["parameters"]["values"][0].get<double>() !=
          static_cast<double>(static_cast<float>(frequency)));
    juce::AudioBuffer<float> audio(2, 128);
    juce::MidiBuffer midi;
    audio.clear();
    render(processor, audio, midi);
    CHECK(processor.scalarBytes() == 8);
    CHECK(audio.getMagnitude(0, 128) > .1f);
    const auto retained = processor.document();
    document["budget"]["boundary_conversion_bytes"] = 0;
    CHECK_FALSE(processor.loadJSON(juce::String(document.dump()), error));
    CHECK(error.contains("boundary_conversion_bytes"));
    CHECK(processor.document() == retained);
    audio.clear();
    render(processor, audio, midi);
    CHECK(processor.scalarBytes() == 8);
    CHECK(audio.getMagnitude(0, 128) > .1f);
    CHECK(processor.failures.load() == 0);
}

TEST_CASE("Editor has no tier selector and precision follows the loaded sound",
          "[tensor-host][product][precision]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    juce::String error;
    Processor source;
    source.prepareToPlay(48000, 128);
    REQUIRE(source.loadJSON(juce::String(sineFixture().dump()), error));
    REQUIRE(source.setTier("Pro", error));
    const auto float64Sound = source.document();

    Processor processor;
    processor.prepareToPlay(48000, 128);
    std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
    for (int i = 0; i < editor->getNumChildComponents(); ++i)
        if (auto* combo = dynamic_cast<juce::ComboBox*>(editor->getChildComponent(i)))
            CHECK_FALSE(combo->getItemText(0) == "Lite");
    CHECK(processor.scalarBytes() == 4);
    REQUIRE(processor.loadJSON(float64Sound, error));
    juce::AudioBuffer<float> audio(2, 128);
    juce::MidiBuffer midi;
    audio.clear();
    render(processor, audio, midi);
    CHECK(processor.scalarBytes() == 8);
    CHECK(processor.inspection().contains("float64 (from the loaded sound)"));
    CHECK(processor.failures.load() == 0);
}

TEST_CASE("Editor instance and tensor inspection leave executable sound unchanged",
          "[tensor-host][product][ui-loop]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 128);
    std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
    auto* console = dynamic_cast<alfa::tensorhost::Editor*>(editor.get());
    REQUIRE(console != nullptr);
    const auto initial = processor.programRevision.load();
    const auto document = processor.document();
    juce::MessageManager::getInstance()->runDispatchLoopUntil(200);
    REQUIRE(processor.programRevision.load() == initial);
    console->snapshotView(1);
    juce::ListBox* instances = nullptr;
    for (auto* child : console->getChildren())
        if (auto* list = dynamic_cast<juce::ListBox*>(child))
            instances = list;
    REQUIRE(instances != nullptr);
    instances->selectRow(1);
    juce::MessageManager::getInstance()->runDispatchLoopUntil(100);
    CHECK(processor.programRevision.load() == initial);
    CHECK(processor.document() == document);
    console->snapshotView(2);
    juce::ComboBox* tensors = nullptr;
    for (auto* child : console->getChildren())
        if (auto* combo = dynamic_cast<juce::ComboBox*>(child);
            combo && combo->getItemText(0) == "Routing tensor")
            tensors = combo;
    REQUIRE(tensors != nullptr);
    tensors->setSelectedId(3, juce::sendNotificationAsync);
    juce::MessageManager::getInstance()->runDispatchLoopUntil(100);
    CHECK(processor.programRevision.load() == initial);
    CHECK(processor.document() == document);
    for (auto* child : console->getChildren())
        if (auto* combo = dynamic_cast<juce::ComboBox*>(child))
            CHECK_FALSE(combo->getItemText(0).contains("Harmonic Field"));
}

TEST_CASE("Play view names controls, follows a learned ranking and renames into the sound",
          "[tensor-host][product][ui-loop]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 128);
    auto document = fanoutFixture();
    document["control_layers"][0]["labels"] = {"Bite", "", "", "", "", "", "", ""};
    document["control_layers"][0]["ranking"] = {
        {"model", std::string(64, 'a')}, {"name", "importance"}, {"importance", {.5, 0, 0, 0, 0, .9, 0, 0}}};
    juce::String error;
    REQUIRE(processor.loadJSON(juce::String(document.dump()), error));
    std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
    auto* console = dynamic_cast<alfa::tensorhost::Editor*>(editor.get());
    REQUIRE(console != nullptr);
    console->snapshotView(0);
    const auto titles = [&]
    {
        std::vector<juce::Label*> found;
        std::function<void(juce::Component&)> visit = [&](juce::Component& parent)
        {
            for (auto* child : parent.getChildren())
            {
                if (!child->isVisible())
                    continue;
                if (auto* label = dynamic_cast<juce::Label*>(child);
                    label && label->isEditableOnDoubleClick() && parent.isVisible())
                    found.push_back(label);
                visit(*child);
            }
        };
        visit(*console);
        std::sort(found.begin(), found.end(),
                  [](auto* a, auto* b) { return a->getScreenX() < b->getScreenX(); });
        return found;
    };
    auto labels = titles();
    REQUIRE(labels.size() == 8);
    CHECK(labels[0]->getText() == "Macro 6");
    CHECK(labels[1]->getText() == "Bite");
    console->snapshotView(4);
    labels = titles();
    REQUIRE(labels.size() == 8);
    CHECK(labels[0]->getText() == "1  X[0,5]");
    CHECK(labels[1]->getText() == "2  Bite");
    juce::TextButton* order = nullptr;
    for (auto* child : console->getChildren())
        if (auto* button = dynamic_cast<juce::TextButton*>(child);
            button && button->getButtonText() == "Learned order")
            order = button;
    REQUIRE(order != nullptr);
    CHECK(order->getToggleState());
    order->triggerClick();
    juce::MessageManager::getInstance()->runDispatchLoopUntil(100);
    labels = titles();
    REQUIRE(labels.size() == 8);
    CHECK(labels[0]->getText() == "Bite");
    CHECK(labels[1]->getText() == "X[0,1]");
    const auto revision = processor.programRevision.load();
    labels[1]->setText("Air", juce::sendNotificationSync);
    juce::MessageManager::getInstance()->runDispatchLoopUntil(300);
    CHECK(processor.programRevision.load() != revision);
    const auto renamed = JSON::parse(processor.document().toStdString());
    CHECK(renamed["control_layers"][0]["labels"][1] == "Air");
    CHECK(renamed["control_layers"][0]["values"] == document["control_layers"][0]["values"]);
    REQUIRE(processor.undoManager().undo());
    CHECK(JSON::parse(processor.document().toStdString())["control_layers"][0]["labels"][1] == "");
}

TEST_CASE("Tensor view shows the matrix and capacity first and opens expert tools on request",
          "[tensor-host][product][ui-loop]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 128);
    std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
    auto* console = dynamic_cast<alfa::tensorhost::Editor*>(editor.get());
    REQUIRE(console != nullptr);
    console->snapshotView(2);
    juce::TextEditor* json = nullptr;
    alfa::tensorhost::CapacityView* capacity = nullptr;
    juce::Button* expert = nullptr;
    for (auto* child : console->getChildren())
    {
        if (auto* text = dynamic_cast<juce::TextEditor*>(child); text && text->isMultiLine() && !json)
            json = text;
        if (auto* view = dynamic_cast<alfa::tensorhost::CapacityView*>(child))
            capacity = view;
        if (child->getComponentID() == "view.expert")
            expert = dynamic_cast<juce::Button*>(child);
    }
    REQUIRE(json != nullptr);
    REQUIRE(capacity != nullptr);
    REQUIRE(expert != nullptr);
    CHECK(capacity->isVisible());
    CHECK_FALSE(json->isVisible());
    CHECK(json->getText().isEmpty());
    const auto revision = processor.programRevision.load();
    expert->triggerClick();
    juce::MessageManager::getInstance()->runDispatchLoopUntil(50);
    CHECK(json->isVisible());
    CHECK(JSON::parse(json->getText().toStdString()) == JSON::parse(processor.document().toStdString()));
    CHECK_FALSE(capacity->isVisible());
    CHECK(processor.programRevision.load() == revision);
    juce::String source;
    const auto usage = alfa::tensorhost::CapacityView::parse(processor.inspection(), source);
    REQUIRE(usage.size() == 5);
    CHECK(usage[0].name == "Primitives");
    CHECK(usage[0].budget >= usage[0].used);
    CHECK(source.isNotEmpty());
}

TEST_CASE("Play shows mapped wave knobs and Debug keeps all eight host controls",
          "[tensor-host][product][ui-loop]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 128);
    const auto find = [](juce::Component& root, const juce::String& id)
    {
        std::function<juce::Component*(juce::Component&)> search =
            [&](juce::Component& parent) -> juce::Component*
        {
            for (auto* child : parent.getChildren())
            {
                if (child->getComponentID() == id)
                    return child;
                if (auto* found = search(*child))
                    return found;
            }
            return nullptr;
        };
        return search(root);
    };
    // Visible together with every parent up to the editor (no desktop window in tests).
    const auto shown = [](juce::Component* c)
    {
        for (; c != nullptr && c->getParentComponent() != nullptr; c = c->getParentComponent())
            if (!c->isVisible())
                return false;
        return true;
    };
    {
        std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
        auto* console = dynamic_cast<alfa::tensorhost::Editor*>(editor.get());
        REQUIRE(console != nullptr);
        console->snapshotView(0);
        auto* debug = dynamic_cast<juce::ComboBox*>(console->findChildWithID("view.debug"));
        REQUIRE(debug != nullptr);
        CHECK(debug->getTextWhenNothingSelected() == "Debug");
        const auto revision = processor.programRevision.load();
        const auto sound = JSON::parse(processor.document().toStdString());
        const auto& values = sound.at("wave_features").at("matrix").at("values");
        for (size_t i = 0; i < 8; ++i)
        {
            bool mapped = false;
            for (size_t k = i; k < values.size(); k += 8)
                mapped = mapped || std::abs(values[k].get<double>()) > 0.0;
            auto* control = find(*console, "wave.wf" + juce::String(static_cast<int>(i)));
            REQUIRE(control != nullptr);
            CHECK(shown(control) == mapped);
        }
        auto* capacity = [&]() -> alfa::tensorhost::CapacityView*
        {
            for (auto* child : console->getChildren())
                if (auto* view = dynamic_cast<alfa::tensorhost::CapacityView*>(child))
                    return view;
            return nullptr;
        }();
        REQUIRE(capacity != nullptr);
        debug->setSelectedId(5, juce::sendNotificationSync);
        CHECK(capacity->isVisible());
        console->snapshotView(3);
        CHECK_FALSE(capacity->isVisible());
        CHECK(debug->getSelectedId() == 0);
        debug->setSelectedId(6, juce::sendNotificationSync);
        CHECK(processor.programRevision.load() == revision);
        for (int i = 0; i < 8; ++i)
        {
            auto* knob =
                dynamic_cast<alfa::tensorhost::ParameterKnob*>(find(*console, "wave.wf" + juce::String(i)));
            REQUIRE(knob != nullptr);
            CHECK(shown(knob));
            CHECK(knob->control().getMinimum() == Catch::Approx(-1));
            CHECK(knob->control().getMaximum() == Catch::Approx(1));
            CHECK(knob->control().getValue() == Catch::Approx(0));
        }
        auto* attack = dynamic_cast<alfa::tensorhost::ParameterKnob*>(find(*console, "wave.wf1"));
        attack->control().setValue(.5, juce::sendNotificationSync);
        CHECK(processor.parameters().getRawParameterValue("wf1")->load() == Catch::Approx(.5));
        auto* reset = dynamic_cast<juce::Button*>(find(*console, "wave.reset"));
        REQUIRE(reset != nullptr);
        reset->triggerClick();
        juce::MessageManager::getInstance()->runDispatchLoopUntil(50);
        CHECK(processor.parameters().getRawParameterValue("wf1")->load() == Catch::Approx(0));

        // Preference faders were removed on 2026-12-05.
        CHECK(find(*console, "wave.pref2") == nullptr);
        CHECK(processor.parameters().getParameter("pref2") == nullptr);
        // Other views do not show the shape row.
        console->snapshotView(2);
        CHECK_FALSE(shown(find(*console, "wave.wf0")));
    }
    std::unique_ptr<juce::AudioProcessorEditor> reopened(processor.createEditor());
    auto* console = dynamic_cast<alfa::tensorhost::Editor*>(reopened.get());
    console->snapshotView(0);
    CHECK(shown(find(*console, "wave.wf1")));
    CHECK_FALSE(shown(find(*console, "wave.wf0")));
}

TEST_CASE("Sound space projects a control layer onto its strongest directions and telemetry follows blocks",
          "[tensor-host][product][ui-loop]")
{
    juce::ScopedJuceInitialiser_GUI gui;
    Processor processor;
    processor.prepareToPlay(48000, 256);
    juce::String error;
    REQUIRE(processor.loadPresetJSON(factory("harmonic-field"), error));
    const auto sound = JSON::parse(processor.document().toStdString());
    const auto projection = alfa::tensorhost::projectControls(
        sound, 0, [](size_t i) { return "p" + juce::String(static_cast<int>(i)); });
    REQUIRE(projection.valid);
    const auto controls = sound["control_layers"][0]["values"].size();
    REQUIRE(projection.first.size() == controls);
    REQUIRE(projection.second.size() == controls);
    double first = 0, second = 0, cross = 0;
    for (size_t i = 0; i < controls; ++i)
    {
        first += projection.first[i] * projection.first[i];
        second += projection.second[i] * projection.second[i];
        cross += projection.first[i] * projection.second[i];
    }
    // Two orthonormal directions, ordered by how much of the sound's change each carries.
    CHECK(first == Catch::Approx(1).margin(1e-6));
    CHECK(second == Catch::Approx(1).margin(1e-6));
    CHECK(cross == Catch::Approx(0).margin(1e-6));
    CHECK(projection.firstShare >= projection.secondShare);
    CHECK(projection.secondShare > 0);
    CHECK(projection.firstShare + projection.secondShare <= 1 + 1e-9);
    CHECK_FALSE(projection.firstMoves.empty());

    const auto blocks = processor.telemetryBlocks.load();
    juce::AudioBuffer<float> audio(2, 256);
    juce::MidiBuffer midi;
    midi.addEvent(juce::MidiMessage::noteOn(1, 60, .8f), 0);
    float level = 0;
    for (int block = 0; block < 8; ++block)
    {
        audio.clear();
        render(processor, audio, midi);
        for (const auto& instance : processor.instanceLevels)
            level = std::max(level, instance.load());
    }
    CHECK(processor.telemetryBlocks.load() >= blocks + 8);
    CHECK(level > 0);
    // Where no projection reaches a parameter, the runtime used exactly the layer mapping:
    // next layer = clamp(base + M v), parameters = base + M_last v.
    const auto& layers = sound["control_layers"];
    std::vector<double> x;
    for (const auto& v : layers[0]["values"])
        x.push_back(v.get<double>());
    std::vector<double> mapped;
    for (size_t l = 0; l < layers.size(); ++l)
    {
        const auto& matrix = layers[l]["matrix"]["values"];
        const auto rows = layers[l]["matrix"]["shape"][0].get<size_t>();
        const bool toParameters = l + 1 == layers.size();
        const auto& base = toParameters ? sound["tensors"]["parameters"]["values"] : layers[l + 1]["values"];
        std::vector<double> next(rows);
        for (size_t r = 0; r < rows; ++r)
        {
            next[r] = base[r].get<double>();
            for (size_t c = 0; c < x.size(); ++c)
                next[r] += matrix[r * x.size() + c].get<double>() * x[c];
            if (!toParameters)
                next[r] = std::clamp(next[r], layers[l + 1]["ranges"][r][0].get<double>(),
                                     layers[l + 1]["ranges"][r][1].get<double>());
        }
        (toParameters ? mapped : x) = std::move(next);
    }
    std::vector<bool> projected(mapped.size(), false);
    for (const auto& entry : sound["projections"])
        projected[entry["parameter_element"].get<size_t>()] = true;
    size_t checked = 0;
    for (size_t i = 0; i < mapped.size() && i < processor.liveParameters.size(); ++i)
        if (!projected[i])
        {
            CHECK(processor.liveParameters[i].load() == Catch::Approx(mapped[i]).margin(1e-4));
            ++checked;
        }
    CHECK(checked > 0);
}
