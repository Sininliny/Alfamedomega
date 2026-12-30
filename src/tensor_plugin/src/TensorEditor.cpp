#include "TensorEditor.h"

#include "CompositionPanel.h"
#include "FactoryPrograms.h"
#include "SoundLibraryPanel.h"
#include "alfa/tensor/Universe.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>

namespace alfa::tensorhost
{
namespace
{
const std::array<juce::String, 12> snapshotIds{"x0", "x1", "x2",         "x3",          "x4",  "x5",
                                               "x6", "x7", "input_gain", "output_gain", "mix", "mode"};
std::string string(const juce::String& s)
{
    return s.toStdString();
}
juce::String js(const std::string& s)
{
    return juce::String(s);
}
class LayerKnob final : public juce::Component
{
public:
    LayerKnob(Processor& p, size_t layer, size_t index, double value, double minimum, double maximum)
        : processor(p)
        , layer_(layer)
        , index_(index)
    {
        label.setText("X[" + juce::String(static_cast<int>(layer)) + "," +
                          juce::String(static_cast<int>(index)) + "]",
                      juce::dontSendNotification);
        label.setJustificationType(juce::Justification::centred);
        label.setFont(alfa::ui::AlfaLookAndFeel::labelFont(12, true));
        addAndMakeVisible(label);
        alfa::ui::visuals::rotaryGesture(slider,
                                         p.uiSettings().getProperty("knob_gesture", "vertical").toString());
        slider.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 82, 16);
        slider.textFromValueFunction = [](double v)
        {
            return compactText(v);
        };
        slider.onDragStart = [this]
        {
            if (onTouched)
                onTouched();
        };
        slider.setRange(minimum, maximum, 0);
        slider.setValue(value, juce::dontSendNotification);
        addAndMakeVisible(slider);
        slider.onDragEnd = [this]
        {
            juce::String error;
            processor.editLayerValue(layer_, index_, slider.getValue(), error);
            slider.setTooltip(error);
        };
        slider.onValueChange = [this]
        {
            if (!slider.isMouseButtonDown())
            {
                juce::String error;
                processor.editLayerValue(layer_, index_, slider.getValue(), error);
                slider.setTooltip(error);
            }
        };
    }
    void resized() override
    {
        // Name under the knob, value as quiet text between them.
        auto r = getLocalBounds();
        label.setBounds(r.removeFromBottom(18));
        slider.setBounds(r);
    }
    // Built before it joins the editor, so it takes the editor's look (value text, fonts) only now.
    void parentHierarchyChanged() override { sendLookAndFeelChange(); }
    void mouseDown(const juce::MouseEvent&) override
    {
        if (onTouched)
            onTouched();
    }
    std::function<void()> onTouched;
    juce::Label& title() { return label; }

private:
    Processor& processor;
    size_t layer_, index_;
    juce::Label label;
    juce::Slider slider;
};
} // namespace
Editor::Editor(Processor& p)
    : AudioProcessorEditor(p)
    , processor_(p)
    , keyboard_(p.keyboard, look_)
    , scope_(p, look_)
    , shape_(p, look_)
    , meters_(p, look_)
    , exploration_(p, look_)
    , influence_(look_)
    , matrix_(look_)
    , capacity_(look_)
    , reach_(look_)
    , space_(look_)
    , heading_(look_)
    , layerState_(look_)
{
    setLookAndFeel(&look_);
    setResizable(true, true);
    setResizeLimits(1040, 700, 1920, 1200);
    const auto saved = p.uiSettings();
    view_ = juce::jlimit(0, int(analysisView), static_cast<int>(saved.getProperty("view", 0)));
    expertOpen_ = static_cast<bool>(saved.getProperty("expert_tools", false));
    setSize(static_cast<int>(saved.getProperty("width", 1280)),
            static_cast<int>(saved.getProperty("height", 800)));
    brand_.setText("Alfamedomega", juce::dontSendNotification);
    brand_.setFont(alfa::ui::AlfaLookAndFeel::labelFont(15.5f, true));
    version_.setText("AUDIO TENSOR SPACE", juce::dontSendNotification);
    version_.setFont(alfa::ui::AlfaLookAndFeel::monoFont(10));
    for (auto* c : std::initializer_list<juce::Component*>{
             &brand_, &version_, &status_, &telemetry_, &library_, &previousSound_, &nextSound_, &savePreset_,
             &openPreset_, &panic_, &bypass_, &a_, &b_, &capture_, &undo_, &redo_, &keyboard_, &meters_})
        addAndMakeVisible(c);
    version_.setVisible(false);
    addChildComponent(shape_);
    status_.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11.5f));
    // Buttons inside a recessed group the editor draws read as segments; tabs as underlined text.
    for (auto* c : std::initializer_list<juce::Button*>{&previousSound_, &nextSound_, &library_, &a_, &b_})
        c->getProperties().set(alfa::ui::AlfaLookAndFeel::lookProperty, "segment");
    addAndMakeVisible(playTab_);
    addAndMakeVisible(settingsTab_);
    addAndMakeVisible(debug_);
    playTab_.setComponentID("view.play");
    playTab_.getProperties().set(alfa::ui::AlfaLookAndFeel::lookProperty, "tab");
    settingsTab_.setComponentID("view.settings");
    playTab_.onClick = [this]
    {
        chooseView(playView);
    };
    settingsTab_.onClick = [this]
    {
        chooseView(settingsView);
    };
    debug_.setComponentID("view.debug");
    debug_.setName("Debug");
    debug_.setTextWhenNothingSelected("Debug");
    debug_.addItem("Sound analysis", analysisView);
    debug_.addItem("Controls", controlsView);
    debug_.addItem("Instances", instancesView);
    debug_.addItem("Tensor", tensorView);
    debug_.addItem("Audio engine", engineView);
    debug_.onChange = [this]
    {
        chooseView(debug_.getSelectedId());
    };
    // Input mode changes which native inputs execute, so it stays visible on every view.
    const std::array<juce::String, 3> modeNames{"Instrument", "FX", "Hybrid"};
    const std::array<juce::String, 3> modeTips{"MIDI input only", "Audio input only",
                                               "Audio and MIDI inputs"};
    for (size_t i = 0; i < modes_.size(); ++i)
    {
        addAndMakeVisible(modes_[i]);
        modes_[i].setButtonText(modeNames[i]);
        modes_[i].setTooltip(modeTips[i] + ". The same tensor sound executes in every mode.");
        modes_[i].setComponentID("mode." + modeNames[i].toLowerCase());
        modes_[i].setClickingTogglesState(true);
        modes_[i].setRadioGroupId(4101);
        modes_[i].getProperties().set(alfa::ui::AlfaLookAndFeel::lookProperty, "segment");
        modes_[i].onClick = [this, i]
        {
            if (modes_[i].getToggleState())
                processor_.setParameterValue("mode", static_cast<float>(i));
        };
    }
    library_.setComponentID("header.library");
    panic_.setComponentID("header.panic");
    previousSound_.setTooltip("Previous sound in the library");
    nextSound_.setTooltip("Next sound in the library");
    previousSound_.onClick = [this]
    {
        stepSound(-1);
    };
    nextSound_.onClick = [this]
    {
        stepSound(1);
    };
    bypassAttachment_ = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        p.parameters(), "bypass", bypass_);
    panic_.onClick = [this]
    {
        processor_.requestPanic();
        showStatus("All notes released");
    };
    undo_.onClick = [this]
    {
        if (processor_.undoManager().undo())
            refreshSound();
    };
    redo_.onClick = [this]
    {
        if (processor_.undoManager().redo())
            refreshSound();
    };
    library_.onClick = [this]
    {
        openLibrary();
    };
    library_.setTooltip("Current sound. Click to browse the library; browsing does not change the sound");
    openPreset_.onClick = [this]
    {
        openPreset();
    };
    savePreset_.onClick = [this]
    {
        savePreset();
    };
    for (int i = 0; i < 8; ++i)
    {
        const auto id = "x" + juce::String(i);
        xAxis_.addItem(id.toUpperCase(), i + 1);
        yAxis_.addItem(id.toUpperCase(), i + 1);
    }
    xAxis_.setSelectedId(static_cast<int>(saved.getProperty("xy_x", 0)) + 1);
    yAxis_.setSelectedId(static_cast<int>(saved.getProperty("xy_y", 1)) + 1);
    xAxis_.onChange = [this]
    {
        exploration_.xId = "x" + juce::String(xAxis_.getSelectedId() - 1);
        exploration_.xName = xAxis_.getText();
        processor_.uiSettings().setProperty("xy_x", xAxis_.getSelectedId() - 1, nullptr);
        exploration_.repaint();
    };
    yAxis_.onChange = [this]
    {
        exploration_.yId = "x" + juce::String(yAxis_.getSelectedId() - 1);
        exploration_.yName = yAxis_.getText();
        processor_.uiSettings().setProperty("xy_y", yAxis_.getSelectedId() - 1, nullptr);
        exploration_.repaint();
    };
    exploration_.xId = "x" + juce::String(xAxis_.getSelectedId() - 1);
    exploration_.xName = xAxis_.getText();
    exploration_.yId = "x" + juce::String(yAxis_.getSelectedId() - 1);
    exploration_.yName = yAxis_.getText();
    a_.onClick = [this]
    {
        if (juce::ModifierKeys::getCurrentModifiers().isShiftDown())
            captureSnapshot(0);
        else
            recallSnapshot(0);
    };
    b_.onClick = [this]
    {
        if (juce::ModifierKeys::getCurrentModifiers().isShiftDown())
            captureSnapshot(1);
        else
            recallSnapshot(1);
    };
    a_.setTooltip("Recall A; Shift-click to capture current sound");
    b_.setTooltip("Recall B; Shift-click to capture current sound");
    capture_.onClick = [this]
    {
        captureSnapshot(selectedSnapshot_);
    };
    inputGain_ = std::make_unique<ParameterKnob>(p, "input_gain", "IN", false, true);
    outputGain_ = std::make_unique<ParameterKnob>(p, "output_gain", "OUT", false, true);
    mix_ = std::make_unique<ParameterKnob>(p, "mix", "MIX", true, true);
    for (auto* c : {inputGain_.get(), outputGain_.get(), mix_.get()})
        addAndMakeVisible(c);
    parameterViewport_.setViewedComponent(&parameterContent_, false);
    routingViewport_.setViewedComponent(&routingContent_, false);
    matrixViewport_.setViewedComponent(&matrix_, false);
    primitives_.setRowHeight(58);
    matrixViewport_.setScrollBarsShown(true, false);
    matrix_.onSelect = [this](int source, int destination)
    {
        selectMatrixCell(source, destination);
    };
    reach_.onSelect = [this](int source)
    {
        selectMatrixCell(source, matrixDestination_);
    };
    // The matrix is the Tensor view; raw JSON, model import and composition open on request.
    expert_.setComponentID("view.expert");
    expert_.setClickingTogglesState(true);
    expert_.setToggleState(expertOpen_, juce::dontSendNotification);
    expert_.setTooltip("Raw tensors as JSON, runtime model import, composition and the compiled report");
    expert_.onClick = [this]
    {
        expertOpen_ = expert_.getToggleState();
        processor_.uiSettings().setProperty("expert_tools", expertOpen_, nullptr);
        chooseView(view_);
    };
    matrixSelection_.setJustificationType(juce::Justification::topLeft);
    newRoute_.setClickingTogglesState(true);
    newRoute_.setTooltip("Add or remove an explicit routing or modulation relationship");
    newRoute_.onClick = [this]
    {
        routeFormOpen_ = newRoute_.getToggleState();
        chooseView(view_);
    };
    matrixSelection_.setFont(alfa::ui::AlfaLookAndFeel::labelFont(13.5f));
    influence_.onEdit = [this](const std::vector<std::pair<size_t, double>>& edits)
    {
        applyInfluence(edits);
    };
    space_.onMove = [this](const std::vector<double>& values, bool final)
    {
        applySpace(values, final);
    };
    layerState_.onSelect = [this](int layer, int index)
    {
        highLayer_ = layer;
        layerSelect_.setSelectedId(layer + 1, juce::dontSendNotification);
        const auto order = controlOrder();
        const auto position =
            std::find(order.begin(), order.end(), static_cast<size_t>(index)) - order.begin();
        highPage_ = static_cast<int>(position) / 8;
        rebuildHighControls();
        refreshSpace();
        focusControl(index);
    };
    for (auto* c : std::initializer_list<juce::Component*>{&scope_,
                                                           &space_,
                                                           &heading_,
                                                           &layerState_,
                                                           &exploration_,
                                                           &xAxis_,
                                                           &yAxis_,
                                                           &layerSelect_,
                                                           &order_,
                                                           &pagePrevious_,
                                                           &pageNext_,
                                                           &primitives_,
                                                           &parameterViewport_,
                                                           &routingViewport_,
                                                           &matrixViewport_,
                                                           &capacity_,
                                                           &reach_,
                                                           &expert_,
                                                           &influence_,
                                                           &newRoute_,
                                                           &matrixSelection_,
                                                           &paramHeader_,
                                                           &routeHeader_,
                                                           &levelHeader_,
                                                           &document_,
                                                           &inspection_,
                                                           &tensorValues_,
                                                           &tensorSelect_,
                                                           &apply_,
                                                           &exportJSON_,
                                                           &importModel_,
                                                           &compose_,
                                                           &addRoute_,
                                                           &removeRoute_,
                                                           &sourceKind_,
                                                           &sourceElement_,
                                                           &routeDestination_,
                                                           &routeWeight_,
                                                           &routeWeightsTensor_,
                                                           &mappingLayer_,
                                                           &matrixValue_,
                                                           &setMatrix_,
                                                           &rawPrevious_,
                                                           &rawNext_,
                                                           &theme_,
                                                           &refresh_,
                                                           &folder_,
                                                           &exportTheme_,
                                                           &showKeyboard_,
                                                           &accent_,
                                                           &gesture_,
                                                           &precision_,
                                                           &resources_,
                                                           &hostPrecision_,
                                                           &importTheme_})
        addChildComponent(c);
    order_.setClickingTogglesState(true);
    order_.setTooltip("Show controls by learned importance, most important first, or by index");
    order_.onClick = [this]
    {
        indexOrder_ = !order_.getToggleState();
        highPage_ = 0;
        rebuildHighControls();
    };
    layerSelect_.onChange = [this]
    {
        highLayer_ = juce::jmax(0, layerSelect_.getSelectedId() - 1);
        highPage_ = 0;
        rebuildHighControls();
        refreshSpace();
    };
    compose_.onClick = [this]
    {
        if (compositionDialog_)
        {
            compositionDialog_->toFront(true);
            return;
        }
        auto safe = juce::Component::SafePointer<Editor>(this);
        const auto startingDocument = processor_.document();
        juce::DialogWindow::LaunchOptions options;
        options.dialogTitle = "Tensor composition";
        options.dialogBackgroundColour = look_.theme().bg;
        options.escapeKeyTriggersCloseButton = true;
        options.useNativeTitleBar = true;
        options.resizable = false;
        options.componentToCentreAround = this;
        options.content.setOwned(new CompositionPanel(
            startingDocument, processor_.getSampleRate() > 0 ? processor_.getSampleRate() : 48000,
            [safe, expected = startingDocument](const juce::String& document, juce::String& error) mutable
            {
                if (!safe)
                {
                    error = "Editor closed";
                    return false;
                }
                if (safe->processor_.document() != expected)
                {
                    error = "Sound changed while composition was open. Close and reopen composition to "
                            "retain those edits.";
                    return false;
                }
                if (!safe->processor_.editConfigurationJSON(document, error))
                    return false;
                expected = safe->processor_.document();
                safe->refreshSound();
                return true;
            },
            &look_.theme()));
        compositionDialog_ = options.launchAsync();
    };
    pagePrevious_.onClick = [this]
    {
        highPage_ = juce::jmax(0, highPage_ - 1);
        rebuildHighControls();
    };
    pageNext_.onClick = [this]
    {
        ++highPage_;
        rebuildHighControls();
    };
    rawPrevious_.onClick = [this]
    {
        rawPage_ = juce::jmax(0, rawPage_ - 1);
        rebuildParameters();
    };
    rawNext_.onClick = [this]
    {
        ++rawPage_;
        rebuildParameters();
    };
    document_.setMultiLine(true);
    document_.setReturnKeyStartsNewLine(true);
    document_.setFont(alfa::ui::AlfaLookAndFeel::monoFont(12));
    inspection_.setMultiLine(true);
    inspection_.setReadOnly(true);
    inspection_.setFont(alfa::ui::AlfaLookAndFeel::monoFont(12));
    tensorValues_.setMultiLine(true);
    tensorValues_.setReadOnly(true);
    tensorValues_.setFont(alfa::ui::AlfaLookAndFeel::monoFont(12));
    tensorSelect_.addItemList({"Routing tensor", "Parameter tensor", "Activation tensor", "Modulation tensor",
                               "Assets and persistent state"},
                              1);
    tensorSelect_.setSelectedId(1);
    tensorSelect_.onChange = [this]
    {
        refreshTensor();
    };
    sourceKind_.addItemList(
        {"audio", "midi", "gesture", "user_preference", "latent_sound", "context", "state", "output_history"},
        1);
    sourceKind_.setSelectedId(1);
    sourceElement_.setText("0");
    sourceElement_.setInputRestrictions(12, "0123456789");
    routeWeightsTensor_.addItemList({"routing", "modulation"}, 1);
    routeWeightsTensor_.setSelectedId(1);
    routeWeightsTensor_.onChange = [this]
    {
        rebuildRoutes();
    };
    addRoute_.onClick = [this]
    {
        addRelationship();
    };
    removeRoute_.onClick = [this]
    {
        try
        {
            auto updated = sound_;
            auto& routes = updated["projections"];
            if (routes.is_array() && !routes.empty())
            {
                routes.erase(routes.end() - 1);
                juce::String error;
                changeDocument(std::move(updated), error);
                showStatus(error.isEmpty() ? "Relationship removed" : error, error.isNotEmpty());
            }
        }
        catch (const std::exception& e)
        {
            showStatus(e.what(), true);
        }
    };
    mappingLayer_.onChange = [this]
    {
        rebuildLayers();
    };
    setMatrix_.onClick = [this]
    {
        setCoefficient();
    };
    apply_.onClick = [this]
    {
        juce::String error;
        if (processor_.loadJSON(document_.getText(), error))
        {
            showStatus("Tensor configuration applied");
            refreshSound();
        }
        else
            showStatus(error, true);
    };
    exportJSON_.onClick = [this]
    {
        chooser_ = std::make_unique<juce::FileChooser>("Export sound tensor", juce::File{}, "*.json");
        auto safe = juce::Component::SafePointer<Editor>(this);
        chooser_->launchAsync(
            juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles |
                juce::FileBrowserComponent::warnAboutOverwriting,
            [safe](const juce::FileChooser& c)
            {
                if (safe && c.getResult() != juce::File{})
                    safe->showStatus(c.getResult().replaceWithText(safe->processor_.document())
                                         ? "Sound exported"
                                         : "Export failed");
            });
    };
    importModel_.onClick = [this]
    {
        chooser_ =
            std::make_unique<juce::FileChooser>("Import runtime compiler model", juce::File{}, "*.json");
        auto safe = juce::Component::SafePointer<Editor>(this);
        chooser_->launchAsync(
            juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
            [safe](const juce::FileChooser& c)
            {
                if (!safe || !c.getResult().existsAsFile())
                    return;
                try
                {
                    auto data = nlohmann::json::parse(safe->processor_.document().toStdString());
                    data["runtimeModel"] =
                        nlohmann::json::parse(c.getResult().loadFileAsString().toStdString());
                    juce::String error;
                    safe->showStatus(safe->changeDocument(std::move(data), error) ? "Runtime model imported"
                                                                                  : error,
                                     error.isNotEmpty());
                }
                catch (const std::exception& e)
                {
                    safe->showStatus(e.what(), true);
                }
            });
    };
    theme_.addItemList(alfa::ui::Theme::builtInNames(), 1);
    const auto ids = alfa::ui::Theme::builtInIds();
    theme_.setSelectedId(juce::jmax(0, ids.indexOf(saved.getProperty("theme", "graphite").toString())) + 1,
                         juce::dontSendNotification);
    theme_.onChange = [this]
    {
        processor_.uiSettings().removeProperty("custom_theme", nullptr);
        applyTheme();
    };
    accent_.addItemList({"Theme default", "Amber", "Teal", "Violet", "Lime", "Rose"}, 1);
    const juce::StringArray accents{"", "E9A23B", "3BB8A6", "A78BE8", "A6CE3F", "E8829E"};
    accent_.setSelectedId(juce::jmax(0, accents.indexOf(saved.getProperty("accent", "").toString())) + 1,
                          juce::dontSendNotification);
    accent_.onChange = [this, accents]
    {
        processor_.uiSettings().setProperty(
            "accent", accents[juce::jlimit(0, accents.size() - 1, accent_.getSelectedId() - 1)], nullptr);
        applyTheme();
    };
    precision_.setFont(alfa::ui::AlfaLookAndFeel::labelFont(13, true));
    resources_.setFont(alfa::ui::AlfaLookAndFeel::labelFont(12));
    hostPrecision_.setFont(alfa::ui::AlfaLookAndFeel::labelFont(12));
    for (auto* note : {&resources_, &hostPrecision_})
        note->setJustificationType(juce::Justification::topLeft);
    resources_.setText("Precision and capacity come from the loaded sound.\nThe Tensor view's report shows "
                       "used / budget for each resource.",
                       juce::dontSendNotification);
    hostPrecision_.setText("Highest 8 host automation ports use float32.\nManual tensor and deeper-layer "
                           "editing preserve double values.",
                           juce::dontSendNotification);
    gesture_.addItemList({"Vertical drag", "Horizontal drag", "Circular drag"}, 1);
    const juce::StringArray gestures{"vertical", "horizontal", "circular"};
    gesture_.setSelectedId(
        juce::jmax(0, gestures.indexOf(saved.getProperty("knob_gesture", "vertical").toString())) + 1,
        juce::dontSendNotification);
    gesture_.onChange = [this, gestures]
    {
        const auto value = gestures[juce::jlimit(0, gestures.size() - 1, gesture_.getSelectedId() - 1)];
        processor_.uiSettings().setProperty("knob_gesture", value, nullptr);
        for (auto* knob : {inputGain_.get(), outputGain_.get(), mix_.get()})
            if (knob && !knob->isFader())
                alfa::ui::visuals::rotaryGesture(knob->control(), value);
        rebuildHighControls();
    };
    importTheme_.onClick = [this]
    {
        chooser_ = std::make_unique<juce::FileChooser>("Import interface theme", juce::File{}, "*.json");
        auto safe = juce::Component::SafePointer<Editor>(this);
        chooser_->launchAsync(
            juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
            [safe](const juce::FileChooser& c)
            {
                if (safe && c.getResult().existsAsFile())
                {
                    const auto text = c.getResult().loadFileAsString();
                    const auto parsed = juce::JSON::parse(text);
                    if (!parsed.isObject())
                    {
                        safe->showStatus("Theme must be a JSON object", true);
                        return;
                    }
                    safe->processor_.uiSettings().setProperty("custom_theme", text, nullptr);
                    safe->applyTheme();
                    safe->showStatus("Imported " + safe->look_.theme().name);
                }
            });
    };
    refresh_.onClick = [this]
    {
        refreshLibrary();
    };
    folder_.onClick = [this]
    {
        chooser_ = std::make_unique<juce::FileChooser>("Select local preset library", store_->directory());
        auto safe = juce::Component::SafePointer<Editor>(this);
        chooser_->launchAsync(
            juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
            [safe](const juce::FileChooser& c)
            {
                if (safe && c.getResult().isDirectory())
                {
                    safe->processor_.uiSettings().setProperty("preset_folder",
                                                              c.getResult().getFullPathName(), nullptr);
                    safe->store_ = std::make_unique<PresetStore>(c.getResult());
                    safe->refreshLibrary();
                }
            });
    };
    exportTheme_.onClick = [this]
    {
        chooser_ = std::make_unique<juce::FileChooser>("Export interface theme", juce::File{}, "*.json");
        auto safe = juce::Component::SafePointer<Editor>(this);
        chooser_->launchAsync(
            juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles |
                juce::FileBrowserComponent::warnAboutOverwriting,
            [safe](const juce::FileChooser& c)
            {
                if (safe && c.getResult() != juce::File{})
                    safe->showStatus(c.getResult().replaceWithText(safe->look_.theme().toJson())
                                         ? "Theme exported"
                                         : "Theme export failed");
            });
    };
    showKeyboard_.setToggleState(static_cast<bool>(saved.getProperty("keyboard", true)),
                                 juce::dontSendNotification);
    showKeyboard_.onClick = [this]
    {
        processor_.uiSettings().setProperty("keyboard", showKeyboard_.getToggleState(), nullptr);
        resized();
    };
    store_ = std::make_unique<PresetStore>(juce::File(
        saved.getProperty("preset_folder", PresetStore::defaultDirectory().getFullPathName()).toString()));
    applyTheme();
    refreshLibrary();
    refreshSound();
    captureSnapshot(0);
    showStatus({});
    chooseView(view_);
    startTimerHz(30);
}
Editor::~Editor()
{
    if (libraryDialog_)
        delete libraryDialog_.getComponent();
    if (compositionDialog_)
        delete compositionDialog_.getComponent();
    stopTimer();
    parameterViewport_.setViewedComponent(nullptr, false);
    routingViewport_.setViewedComponent(nullptr, false);
    matrixViewport_.setViewedComponent(nullptr, false);
    setLookAndFeel(nullptr);
}
void Editor::paint(juce::Graphics& g)
{
    const auto& t = look_.theme();
    g.fillAll(t.bg);
    namespace visuals = alfa::ui::visuals;
    // Mark: a ring with an omega, in the accent.
    {
        const auto mark = brandArea_.toFloat().withWidth(22).withSizeKeepingCentre(20, 20);
        g.setColour(t.accent);
        g.drawEllipse(mark.reduced(1), 1.6f);
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(12.5f, true));
        g.drawText(juce::String::charToString(static_cast<juce::juce_wchar>(0x03A9)), mark.translated(0, -0.5f),
                   juce::Justification::centred);
    }
    for (const auto& group : {modesArea_, snapshotArea_, presetArea_})
        if (!group.isEmpty())
            visuals::recessed(g, t, group.toFloat(), 8);
    if (view_ == playView)
    {
        if (space_.isVisible())
            visuals::panel(g, t, spaceArea_, "Sound space", "Drag to explore", t.accent);
        if (!highArea_.isEmpty())
            visuals::panel(g, t, highArea_, "Macros", {}, t.accent);
    }
    if (view_ == analysisView)
    {
        const auto& projection = space_.projection();
        const auto layerCount = sound_.value("control_layers", nlohmann::json::array()).size();
        juce::String shares;
        if (projection.valid)
            shares = "layer " + juce::String(static_cast<int>(projection.layer)) + " · " +
                     juce::String(static_cast<int>(projection.first.size())) + " X    " +
                     juce::String(juce::CharPointer_UTF8("\xe2\x86\x94 ")) +
                     juce::String(juce::roundToInt(projection.firstShare * 100)) + "%   " +
                     juce::String(juce::CharPointer_UTF8("\xe2\x86\x95 ")) +
                     juce::String(juce::roundToInt(projection.secondShare * 100)) + "%";
        else if (layerCount)
            shares = "layer " + juce::String(highLayer_);
        visuals::panel(g, t, spaceArea_, "Sound space", shares, t.accent);
        visuals::panel(g, t, highArea_, "Controls", {}, t.accent);
    }
    if (view_ == controlsView)
    {
        surface(g, t, highArea_, "Controls", "layer " + juce::String(highLayer_) + ", squares show what each control moves");
        surface(g, t, influenceArea_, "Influence", "what the focused control reaches; drag to change");
        surface(g, t, layerStateArea_, "Layer state", "every layer, live; click a bar");
        surface(g, t, xyArea_, "XY", "two explicit axes");
    }
    if (view_ == instancesView)
    {
        surface(g, t, primitiveArea_, "Instances", "voices together");
        surface(g, t, parameterArea_, "Parameters");
        surface(g, t, routingArea_, "Relationships", "routing / modulation");
    }
    if (view_ == tensorView)
    {
        surface(g, t, layerArea_, "Control matrix", "columns drive rows");
        if (expertOpen_)
            surface(g, t, tensorArea_, "Expert tools", "raw tensors and compiled report");
        else
        {
            surface(g, t, selectionArea_, "Selected coefficient");
            surface(g, t, capacityArea_, "Capacity", "what this sound uses");
            surface(g, t, reachArea_, "Reach", "how strongly each control drives the next layer");
        }
    }
    if (view_ == settingsView || view_ == engineView)
        paintSettings(g);
    if (isDebug())
        paintFlow(g, flowArea_);
}
void Editor::paintOverChildren(juce::Graphics& g)
{
    if (view_ == analysisView || view_ == controlsView)
        paintFingerprints(g);
}
void Editor::paintFingerprints(juce::Graphics& g)
{
    // Under each knob, one square per primitive group: what a positive turn of that control does to the
    // group's most affected parameter, amber up and blue down, brighter for more. Linear through the
    // authored matrices, as a fraction of each parameter's range.
    const auto& projection = space_.projection();
    if (!projection.valid || projection.layer != static_cast<size_t>(highLayer_) || projection.perUnit.empty())
        return;
    const auto& t = look_.theme();
    const auto groups = juce::jmin<size_t>(groups_.size(), 12);
    std::vector<std::vector<double>> prints;
    double largest = 0;
    for (const auto control : highIndices_)
    {
        std::vector<double> row(groups);
        for (size_t k = 0; k < groups; ++k)
            for (const auto& member : groups_[k].members)
                for (size_t q = 0; q < member.count; ++q)
                {
                    const auto d = member.offset + q;
                    if (d >= projection.perUnit.size() || control >= projection.perUnit[d].size() ||
                        d >= projection.rowScale.size())
                        continue;
                    const auto v = projection.perUnit[d][control] * projection.rowScale[d];
                    if (std::abs(v) > std::abs(row[k]))
                        row[k] = v;
                }
        for (const auto v : row)
            largest = juce::jmax(largest, std::abs(v));
        prints.push_back(std::move(row));
    }
    if (largest <= 0)
        return;
    for (size_t i = 0; i < prints.size() && i < highControls_.size(); ++i)
    {
        const auto bounds = highControls_[i]->getBounds().toFloat();
        constexpr float size = 5, gap = 2;
        const auto width = static_cast<float>(groups) * (size + gap) - gap;
        auto x = bounds.getCentreX() - width / 2;
        const auto y = bounds.getBottom() + 4;
        for (const auto v : prints[i])
        {
            const auto amount = static_cast<float>(std::abs(v) / largest);
            g.setColour(amount < 0.02f ? alfa::ui::visuals::gridColour(t).withMultipliedAlpha(3.0f)
                                       : (v > 0 ? t.accent : t.mod).withAlpha(0.25f + 0.75f * amount));
            g.fillRoundedRectangle(juce::Rectangle<float>(x, y, size, size), 1.2f);
            x += size + gap;
        }
    }
}
void Editor::paintSettings(juce::Graphics& g)
{
    const auto& t = look_.theme();
    for (const auto& card : settingsCards_)
        surface(g, t, card.area, card.title, card.note);
    g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11.5f, true));
    for (const auto& [area, text] : settingsLabels_)
    {
        g.setColour(t.text2);
        g.drawText(text, area, juce::Justification::bottomLeft, true);
    }
    if (view_ == settingsView)
    {
        // Palette: the theme's colours as swatches, so a theme can be judged before it is exported.
        {
            const std::array<std::pair<const char*, juce::Colour>, 8> swatches{{{"Background", t.bg},
                                                                                {"Panel", t.panel},
                                                                                {"Line", t.line},
                                                                                {"Text", t.text},
                                                                                {"Secondary", t.text2},
                                                                                {"Accent", t.accent},
                                                                                {"Modulation", t.mod},
                                                                                {"Warning", t.warn}}};
            const auto pitch =
                juce::jlimit(30.0f, 90.0f, static_cast<float>(paletteArea_.getHeight() + 8) / 4.0f);
            const auto width = (static_cast<float>(paletteArea_.getWidth()) - 10.0f) / 2.0f;
            for (size_t i = 0; i < swatches.size(); ++i)
            {
                const auto cell = juce::Rectangle<float>(
                    static_cast<float>(paletteArea_.getX()) + static_cast<float>(i % 2) * (width + 10.0f),
                    static_cast<float>(paletteArea_.getY()) + static_cast<float>(i / 2) * pitch, width,
                    pitch - 8.0f);
                if (cell.getBottom() > static_cast<float>(paletteArea_.getBottom()))
                    break;
                alfa::ui::visuals::recessed(g, t, cell, 6);
                const auto chip = cell.reduced(5).withWidth(cell.getHeight() - 10);
                g.setColour(swatches[i].second);
                g.fillRoundedRectangle(chip, 4);
                g.setColour(t.line);
                g.drawRoundedRectangle(chip, 4, 1);
                auto text = cell.withTrimmedLeft(chip.getRight() - cell.getX() + 8).reduced(0, 3);
                g.setColour(t.text);
                g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11.5f, true));
                g.drawText(swatches[i].first, text.removeFromTop(text.getHeight() / 2),
                           juce::Justification::bottomLeft, true);
                g.setColour(t.text2);
                g.setFont(alfa::ui::AlfaLookAndFeel::monoFont(10));
                g.drawText("#" + swatches[i].second.toDisplayString(false), text,
                           juce::Justification::topLeft, true);
            }
        }
        // Library: where sounds are kept and how many there are.
        {
            auto note = libraryNote_.toFloat();
            g.setColour(t.text);
            g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(12, true));
            const auto count = store_ ? static_cast<int>(store_->entries().size()) : 0;
            g.drawText(juce::String(count) + (count == 1 ? " sound" : " sounds") + " in the library",
                       note.removeFromTop(20), juce::Justification::centredLeft, true);
            g.setColour(t.text2);
            g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11));
            g.drawFittedText(store_ ? store_->directory().getFullPathName() : juce::String{},
                             note.toNearestInt(), juce::Justification::topLeft, 3);
        }
        return;
    }
    // Engine: live readouts as tiles that share the card's height.
    {
        size_t state = 0;
        try
        {
            for (const auto& instance : sound_.at("instances"))
                state += instance.value("state_size", size_t(0));
        }
        catch (const std::exception&)
        {
        }
        const auto rate = processor_.getSampleRate();
        const auto latency = processor_.getLatencySamples();
        const std::array<std::pair<juce::String, juce::String>, 6> stats{
            {{"Sample rate", compactText(rate / 1000.0) + " kHz"},
             {"Block time", juce::String(processor_.blockMilliseconds.load(), 2) + " ms"},
             {"Latency", juce::String(latency) + " samples"},
             {"Active notes", juce::String(processor_.activeNotes.load())},
             {"State values", juce::String(static_cast<int>(state))},
             {"Channels", juce::String(processor_.getTotalNumInputChannels()) + " in  /  " +
                              juce::String(processor_.getTotalNumOutputChannels()) + " out"}}};
        const auto area = engineArea_.toFloat();
        const auto width = (area.getWidth() - 8.0f) / 2.0f;
        const auto pitch = juce::jlimit(50.0f, 96.0f, area.getHeight() / 3.0f);
        for (size_t i = 0; i < stats.size(); ++i)
        {
            const auto cell = juce::Rectangle<float>(area.getX() + static_cast<float>(i % 2) * (width + 8.0f),
                                                     area.getY() + static_cast<float>(i / 2) * pitch, width, pitch - 8.0f);
            if (cell.getBottom() > area.getBottom() + 1.0f)
                break;
            alfa::ui::visuals::recessed(g, t, cell, 6);
            const auto text = cell.withSizeKeepingCentre(cell.getWidth(), 38).reduced(10, 0);
            g.setColour(t.text);
            g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(pitch > 70 ? 18.0f : 15.0f, true));
            g.drawText(stats[i].second, text.withTrimmedBottom(16), juce::Justification::bottomLeft, true);
            g.setColour(t.text2);
            g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(10.5f));
            g.drawText(stats[i].first, text.withTrimmedTop(24), juce::Justification::topLeft, true);
        }
    }
}
void Editor::paintFlow(juce::Graphics& g, juce::Rectangle<int> area)
{
    // Live readouts as label / value pairs, right-aligned before the meters.
    const auto& t = look_.theme();
    size_t state = 0;
    try
    {
        for (const auto& instance : sound_.at("instances"))
            state += instance.value("state_size", size_t(0));
    }
    catch (const std::exception&)
    {
    }
    const std::array<std::pair<juce::String, juce::String>, 4> stats{
        {{"STATE", juce::String(static_cast<int>(state))},
         {"NOTES", juce::String(processor_.activeNotes.load())},
         {"RATE", compactText(processor_.getSampleRate() / 1000.0) + " kHz"},
         {"BLOCK", juce::String(processor_.blockMilliseconds.load(), 2) + " ms"}}};
    const auto label = alfa::ui::AlfaLookAndFeel::labelFont(10, true);
    const auto value = alfa::ui::AlfaLookAndFeel::labelFont(11.5f, true);
    for (auto it = stats.rbegin(); it != stats.rend(); ++it)
    {
        const auto valueWidth = juce::roundToInt(juce::GlyphArrangement::getStringWidth(value, it->second)) + 2;
        const auto labelWidth = juce::roundToInt(juce::GlyphArrangement::getStringWidth(label, it->first)) + 8;
        if (area.getWidth() < valueWidth + labelWidth)
            break;
        g.setColour(t.text);
        g.setFont(value);
        g.drawText(it->second, area.removeFromRight(valueWidth), juce::Justification::centredRight, false);
        g.setColour(t.text2);
        g.setFont(label);
        g.drawText(it->first, area.removeFromRight(labelWidth), juce::Justification::centredLeft, false);
        area.removeFromRight(16);
    }
}
void Editor::resized()
{
    if (getWidth() < 1)
        return;
    // Header: Play and Debug on the left, performance and settings on the right.
    auto top = juce::Rectangle<int>(20, 12, getWidth() - 40, 28);
    brandArea_ = top.removeFromLeft(150);
    brand_.setBounds(brandArea_.withTrimmedLeft(28));
    top.removeFromLeft(16);
    playTab_.setBounds(top.removeFromLeft(80));
    top.removeFromLeft(10);
    debug_.setBounds(top.removeFromLeft(154));
    settingsTab_.setBounds(top.removeFromRight(76));
    top.removeFromRight(8);
    panic_.setBounds(top.removeFromRight(72));
    top.removeFromRight(8);
    bypass_.setBounds(top.removeFromRight(86));
    top.removeFromRight(12);
    modesArea_ = top.removeFromRight(juce::jmin(222, top.getWidth()));
    {
        auto modes = modesArea_.reduced(3);
        const auto modeWidth = modes.getWidth() / static_cast<int>(modes_.size());
        for (auto& mode : modes_)
            mode.setBounds(modes.removeFromLeft(modeWidth));
    }
    // Sound bar: the current sound in a recessed field, then file, snapshots and history.
    auto browser = juce::Rectangle<int>(20, 50, getWidth() - 40, 28);
    redo_.setBounds(browser.removeFromRight(48));
    browser.removeFromRight(6);
    undo_.setBounds(browser.removeFromRight(48));
    browser.removeFromRight(10);
    capture_.setBounds(browser.removeFromRight(84));
    browser.removeFromRight(10);
    snapshotArea_ = browser.removeFromRight(66);
    {
        auto ab = snapshotArea_.reduced(3);
        a_.setBounds(ab.removeFromLeft(ab.getWidth() / 2));
        b_.setBounds(ab);
    }
    browser.removeFromRight(10);
    openPreset_.setBounds(browser.removeFromRight(72));
    browser.removeFromRight(8);
    savePreset_.setBounds(browser.removeFromRight(82));
    browser.removeFromRight(10);
    presetArea_ = browser;
    {
        auto inner = presetArea_.reduced(3);
        previousSound_.setBounds(inner.removeFromLeft(28));
        nextSound_.setBounds(inner.removeFromRight(28));
        library_.setBounds(inner.reduced(4, 0));
    }
    const auto keyboardHeight = showKeyboard_.getToggleState() ? 68 : 0;
    keyboard_.setVisible(keyboardHeight != 0);
    keyboard_.setBounds(20, getHeight() - keyboardHeight - 12, getWidth() - 40, keyboardHeight);
    // All 75 white keys of the MIDI range fill the width.
    keyboard_.setKeyWidth(static_cast<float>(keyboard_.getWidth()) / 75.0f);
    footer_ = {20, getHeight() - 12 - keyboardHeight - (keyboardHeight ? 8 : 0) - 28, getWidth() - 40, 28};
    workspace_ = {20, 90, getWidth() - 40, footer_.getY() - 8 - 90};

    // Play gives the spectrum and sound space the full width. Analysis adds elements and headings.
    auto play = workspace_;
    constexpr int gap = 10;
    shapeArea_ = {};
    if (view_ == controlsView)
    {
        highArea_ = play.removeFromTop(juce::jmin(184, play.getHeight() * 2 / 5));
        play.removeFromTop(gap);
        xyArea_ = play.removeFromRight(juce::jlimit(240, 340, play.getWidth() / 4));
        play.removeFromRight(gap);
        layerStateArea_ = play.removeFromRight(play.getWidth() * 9 / 20);
        play.removeFromRight(gap);
        influenceArea_ = play;
    }
    else
    {
        highArea_ = {};
        if (view_ != playView || !highControls_.empty())
        {
            highArea_ = play.removeFromBottom(juce::jlimit(118, 132, play.getHeight() / 4));
            play.removeFromBottom(gap);
        }
        // Short editors drop the shape row's direction words so the sound keeps a readable height.
        const auto compactShape = workspace_.getHeight() < 560;
        shape_.setCompact(compactShape);
        if (shape_.isVisible())
        {
            shapeArea_ = play.removeFromBottom(WaveControls::preferredHeight(compactShape));
            play.removeFromBottom(gap);
        }
        if (view_ == playView)
        {
            spaceArea_ = {};
            if (space_.isVisible())
            {
                spaceArea_ = play.removeFromRight(play.getWidth() * 2 / 5);
                play.removeFromRight(gap);
            }
            scopeArea_ = play;
        }
        else
        {
            auto right = play.removeFromRight(juce::jlimit(320, 440, play.getWidth() * 33 / 100));
            play.removeFromRight(gap);
            // The heading takes the rows it lists and no more; the sound space takes the rest.
            headingArea_ = right.removeFromBottom(juce::jlimit(
                96, right.getHeight() / 2, HeadingView::preferredHeight(groups_.size(), right.getWidth())));
            right.removeFromBottom(gap);
            spaceArea_ = right;
            scopeArea_ = play.removeFromTop(
                juce::jmax(play.getHeight() * 44 / 100, juce::jmin(128, play.getHeight() / 2)));
            play.removeFromTop(gap);
            elementsArea_ = play;
            // Elements share one row; as many as fit at a readable width.
            const auto fit = juce::jlimit(1, 5, (elementsArea_.getWidth() + gap) / (150 + gap));
            const auto shown = juce::jmin(fit, static_cast<int>(elements_.size()));
            const auto cellWidth = shown > 0 ? (elementsArea_.getWidth() - (shown - 1) * gap) / shown : 0;
            for (int i = 0; i < static_cast<int>(elements_.size()); ++i)
            {
                auto& element = *elements_[static_cast<size_t>(i)];
                element.setVisible(view_ == analysisView && i < shown);
                if (i < shown)
                    element.setBounds(
                        i == shown - 1 ? elementsArea_.withLeft(elementsArea_.getX() + i * (cellWidth + gap))
                                       : juce::Rectangle<int>(elementsArea_.getX() + i * (cellWidth + gap),
                                                              elementsArea_.getY(), cellWidth,
                                                              elementsArea_.getHeight()));
            }
        }
    }
    space_.setBounds(spaceArea_.reduced(10).withTrimmedTop(24));
    heading_.setBounds(headingArea_);
    layerState_.setBounds(layerStateArea_.reduced(16, 12).withTrimmedTop(26));
    auto high = highArea_.reduced(14, view_ == controlsView ? 14 : 8);
    high.removeFromTop(view_ == controlsView ? 26 : 22);
    auto highToolbar = view_ == controlsView
                           ? high.removeFromTop(28)
                           : highArea_.reduced(14, 0).withY(highArea_.getY() + 6).withHeight(24);
    if (view_ == controlsView)
        layerSelect_.setBounds(highToolbar.removeFromLeft(160));
    else
        highToolbar.removeFromLeft(90);
    if (ranked_)
        order_.setBounds(highToolbar.removeFromLeft(130).withTrimmedLeft(8));
    pageNext_.setBounds(highToolbar.removeFromRight(26).reduced(0, 1));
    highToolbar.removeFromRight(4);
    pagePrevious_.setBounds(highToolbar.removeFromRight(26).reduced(0, 1));
    levelHeader_.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11));
    levelHeader_.setColour(juce::Label::textColourId, look_.theme().text2);
    levelHeader_.setJustificationType(view_ == controlsView ? juce::Justification::centredLeft
                                                            : juce::Justification::centredRight);
    levelHeader_.setBounds(highToolbar.reduced(8, 0));
    high.removeFromTop(view_ == controlsView ? 6 : 2);
    high.removeFromBottom(10); // fingerprints
    const auto highWidth = high.getWidth() / 8;
    // A short page sits centred under its title row rather than leaving a hole at the right.
    high.removeFromLeft(highWidth * (8 - static_cast<int>(highControls_.size())) / 2);
    for (size_t i = 0; i < highControls_.size(); ++i)
        highControls_[i]->setBounds(high.removeFromLeft(highWidth).reduced(3, 0));
    influence_.setBounds(influenceArea_.reduced(16, 12).withTrimmedTop(24));
    auto xp = xyArea_.reduced(14);
    xp.removeFromTop(28);
    auto axes = xp.removeFromTop(28);
    xAxis_.setBounds(axes.removeFromLeft(axes.getWidth() / 2).reduced(2, 0));
    yAxis_.setBounds(axes.reduced(2, 0));
    exploration_.setBounds(xp.withTrimmedTop(6));
    scope_.setBounds(scopeArea_);
    shape_.setBounds(shapeArea_);

    // Structure: instances, the selected instance's parameters, and the relationships into it.
    primitiveArea_ = workspace_;
    parameterArea_ = primitiveArea_;
    primitiveArea_.setWidth(juce::jlimit(240, 300, workspace_.getWidth() / 4));
    parameterArea_.removeFromLeft(primitiveArea_.getWidth() + 12);
    routingArea_ = parameterArea_.removeFromRight(juce::jlimit(300, 420, parameterArea_.getWidth() * 2 / 5));
    parameterArea_.removeFromRight(12);
    primitives_.setBounds(primitiveArea_.reduced(10).withTrimmedTop(28));
    // Cards share the list's height, so a sound with few groups shows each group's values instead of a hole.
    primitives_.setRowHeight(juce::jlimit(58, 132, primitives_.getHeight() / juce::jmax(1, getNumRows())));
    auto params = parameterArea_.reduced(10).withTrimmedTop(26);
    paramHeader_.setBounds(params.removeFromTop(25));
    // Paging only exists for the raw parameter list; a primitive's rows always fit one list.
    const auto raw = selectedPrimitive_ == 0;
    rawPrevious_.setVisible(view_ == instancesView && raw);
    rawNext_.setVisible(view_ == instancesView && raw);
    if (raw)
    {
        auto rawButtons = params.removeFromBottom(32);
        rawPrevious_.setBounds(rawButtons.removeFromLeft(rawButtons.getWidth() / 2).reduced(2));
        rawNext_.setBounds(rawButtons.reduced(2));
    }
    parameterViewport_.setBounds(params);
    parameterContent_.setSize(juce::jmax(1, parameterViewport_.getWidth() - 14),
                              static_cast<int>(parameterRows_.size()) * 46);
    for (size_t i = 0; i < parameterRows_.size(); ++i)
        parameterRows_[i]->setBounds(0, static_cast<int>(i) * 46, parameterContent_.getWidth(), 46);
    auto routes = routingArea_.reduced(10).withTrimmedTop(26);
    routeHeader_.setBounds(routes.removeFromTop(25));
    auto toggle = routes.removeFromBottom(34);
    newRoute_.setBounds(toggle.reduced(2));
    if (routeFormOpen_)
    {
        auto controls = routes.removeFromBottom(164);
        auto routeRow = controls.removeFromTop(30);
        sourceKind_.setBounds(routeRow.removeFromLeft(routeRow.getWidth() * 2 / 3).reduced(2));
        sourceElement_.setBounds(routeRow.reduced(2));
        routeDestination_.setBounds(controls.removeFromTop(30).reduced(2));
        routeRow = controls.removeFromTop(30);
        routeWeightsTensor_.setBounds(routeRow.removeFromLeft(routeRow.getWidth() / 2).reduced(2));
        routeWeight_.setBounds(routeRow.reduced(2));
        addRoute_.setBounds(controls.removeFromTop(34).reduced(2));
        removeRoute_.setBounds(controls.removeFromTop(34).reduced(2));
        routes.removeFromBottom(6);
    }
    routingViewport_.setBounds(routes);
    routingContent_.setSize(juce::jmax(1, routingViewport_.getWidth() - 14),
                            static_cast<int>(routeRows_.size()) * 50);
    for (size_t i = 0; i < routeRows_.size(); ++i)
        routeRows_[i]->setBounds(0, static_cast<int>(i) * 50, routingContent_.getWidth(), 50);

    // Tensor: the control matrix fills the view; the selected coefficient and capacity sit beside it.
    // Expert tools replace that column only when asked for.
    layerArea_ = workspace_;
    tensorArea_ = layerArea_.removeFromRight(expertOpen_ ? workspace_.getWidth() / 2
                                                         : juce::jlimit(300, 380, workspace_.getWidth() / 3));
    layerArea_.removeFromRight(12);
    // Selected coefficient and capacity take what they show; the reach of each control fills the rest.
    selectionArea_ = tensorArea_.withHeight(juce::jmin(150, tensorArea_.getHeight() / 3));
    capacityArea_ = tensorArea_.withTrimmedTop(selectionArea_.getHeight() + 10);
    reachArea_ = capacityArea_.withTrimmedTop(
        juce::jlimit(capacity_.minimumHeight(capacityArea_.getWidth() - 28) + 42,
                     juce::jmax(capacity_.minimumHeight(capacityArea_.getWidth() - 28) + 42,
                                capacity_.preferredHeight(capacityArea_.getWidth() - 28) + 42),
                     capacityArea_.getHeight() - 10 - 56 - reach_.preferredHeight()) + 10);
    capacityArea_.setBottom(reachArea_.getY() - 10);
    reach_.setBounds(reachArea_.reduced(14).withTrimmedTop(28));
    auto layers = layerArea_.reduced(12).withTrimmedTop(28);
    auto layerRow = layers.removeFromTop(30);
    mappingLayer_.setBounds(layerRow.removeFromLeft(juce::jmin(220, layerRow.getWidth() / 2)));
    expert_.setBounds(layerRow.removeFromRight(130));
    layers.removeFromTop(8);
    matrixViewport_.setBounds(layers);
    matrix_.setSize(juce::jmax(1, layers.getWidth() - 12), matrix_.preferredHeight(layers.getHeight()));
    auto selection = selectionArea_.reduced(14).withTrimmedTop(28);
    matrixSelection_.setBounds(selection.removeFromTop(juce::jmax(40, selection.getHeight() - 40)));
    auto edit = selection.removeFromBottom(32);
    setMatrix_.setBounds(edit.removeFromRight(130));
    matrixValue_.setBounds(edit.withTrimmedRight(8));
    capacity_.setBounds(capacityArea_.reduced(14).withTrimmedTop(28));
    auto tensor = tensorArea_.reduced(12).withTrimmedTop(28);
    auto tensorTools = tensor.removeFromTop(30);
    importModel_.setBounds(tensorTools.removeFromRight(150).reduced(2, 0));
    exportJSON_.setBounds(tensorTools.removeFromRight(96).reduced(2, 0));
    apply_.setBounds(tensorTools.removeFromRight(92).reduced(2, 0));
    tensorSelect_.setBounds(tensorTools.reduced(0, 0).withTrimmedRight(4));
    tensorValues_.setBounds(tensor.removeFromTop(tensor.getHeight() / 4).reduced(0, 6));
    compose_.setBounds(tensor.removeFromTop(30).reduced(0, 2));
    document_.setBounds(tensor.removeFromTop(tensor.getHeight() * 3 / 5).reduced(0, 5));
    inspection_.setBounds(tensor.reduced(0, 5));

    settingsArea_ = workspace_;
    layoutSettings();

    {
        auto row = footer_;
        for (auto* fader : {inputGain_.get(), mix_.get(), outputGain_.get()})
            if (fader)
            {
                fader->setBounds(row.removeFromLeft(juce::jlimit(150, 200, footer_.getWidth() / 7)));
                row.removeFromLeft(16);
            }
        meters_.setBounds(footer_.withLeft(footer_.getRight() - 120).reduced(0, 3));
        row.removeFromRight(136);
        telemetry_.setBounds(row.removeFromRight(110));
        status_.setBounds(row.removeFromLeft(isDebug() ? juce::jmin(240, row.getWidth()) : row.getWidth()));
        flowArea_ = row.withTrimmedLeft(8);
    }
    processor_.uiSettings().setProperty("width", getWidth(), nullptr);
    processor_.uiSettings().setProperty("height", getHeight(), nullptr);
}
void Editor::layoutSettings()
{
    settingsLabels_.clear();
    settingsCards_.clear();
    constexpr int gap = 10;
    auto area = settingsArea_;
    const auto inner = [](juce::Rectangle<int> card)
    {
        return card.reduced(16, 14).withTrimmedTop(30);
    };
    if (view_ == engineView)
    {
        auto engine = area.removeFromRight(area.getWidth() * 2 / 5);
        area.removeFromRight(gap);
        settingsCards_.push_back({area, "This sound", "resources and precision"});
        settingsCards_.push_back({engine, "Audio engine", "live"});
        engineArea_ = inner(engine);
        auto resources = inner(area);
        precision_.setBounds(resources.removeFromTop(24));
        resources.removeFromTop(4);
        hostPrecision_.setBounds(resources.removeFromBottom(36));
        resources_.setBounds(resources.removeFromBottom(36));
        capacity_.setBounds(resources.reduced(0, 8));
        return;
    }
    if (view_ != settingsView)
        return;
    auto appearance = area.removeFromLeft((area.getWidth() - gap) / 2);
    area.removeFromLeft(gap);
    auto playing = area.removeFromTop(144);
    area.removeFromTop(gap);
    auto library = area;
    settingsCards_.push_back({appearance, "Appearance", {}});
    settingsCards_.push_back({playing, "Playing", {}});
    settingsCards_.push_back({library, "Sound library", {}});
    const auto label = [this](juce::Rectangle<int>& column, const juce::String& text)
    {
        settingsLabels_.push_back({column.removeFromTop(20), text});
        column.removeFromTop(4);
    };

    auto left = inner(appearance);
    label(left, "Theme");
    theme_.setBounds(left.removeFromTop(30));
    left.removeFromTop(8);
    auto row = left.removeFromTop(30);
    exportTheme_.setBounds(row.removeFromLeft((row.getWidth() - 8) / 2));
    row.removeFromLeft(8);
    importTheme_.setBounds(row);
    left.removeFromTop(14);
    label(left, "Accent colour");
    accent_.setBounds(left.removeFromTop(30));
    left.removeFromTop(14);
    label(left, "Palette");
    paletteArea_ = left;

    auto play = inner(playing);
    auto keys = play.removeFromRight(juce::jmin(150, play.getWidth() / 3));
    play.removeFromRight(12);
    label(play, "Knob drag");
    gesture_.setBounds(play.removeFromTop(30));
    label(keys, "Display");
    showKeyboard_.setBounds(keys.removeFromTop(30));

    auto folder = inner(library);
    row = folder.removeFromTop(30);
    folder_.setBounds(row.removeFromLeft((row.getWidth() - 8) / 2));
    row.removeFromLeft(8);
    refresh_.setBounds(row);
    folder.removeFromTop(8);
    libraryNote_ = folder;
}
void Editor::updateControlVisibility()
{
    const auto controls = hasScope() || view_ == controlsView;
    const auto paging = pagePrevious_.isEnabled() || pageNext_.isEnabled();
    pagePrevious_.setVisible(controls && paging);
    pageNext_.setVisible(controls && paging);
    levelHeader_.setVisible(controls && isDebug());
    order_.setVisible(controls && isDebug() && ranked_);
    for (auto& knob : highControls_)
        knob->setVisible(controls);
}
void Editor::updateShapeVisibility()
{
    // A runtime model takes precedence over the optional fallback matrix, just as in TensorExecution.
    size_t width = 0;
    if (sound_.contains("runtimeModel"))
        width = sound_.at("runtimeModel").at("input_widths").at("wave_feature").get<size_t>();
    if (sound_.contains("runtimeModels"))
        for (const auto& entry : sound_.at("runtimeModels"))
            width = std::max(width, entry.at("model").at("input_widths").at("wave_feature").get<size_t>());
    for (size_t i = 0; i < waveMask_.size(); ++i)
        waveMask_[i] = i < width;
    if (!width && sound_.contains("wave_features"))
    {
        const auto& values = sound_.at("wave_features").at("matrix").at("values");
        for (size_t i = 0; i < values.size(); ++i)
            if (std::abs(values[i].get<double>()) > 0.0)
                waveMask_[i % waveMask_.size()] = true;
    }
}
void Editor::chooseView(int index)
{
    const auto wasPlay = view_ == playView;
    view_ = juce::jlimit(0, int(analysisView), index);
    playTab_.setToggleState(view_ == playView, juce::dontSendNotification);
    settingsTab_.setToggleState(view_ == settingsView, juce::dontSendNotification);
    debug_.setSelectedId(isDebug() ? view_ : 0, juce::dontSendNotification);
    if (wasPlay != (view_ == playView))
    {
        rebuildHighControls();
        refreshSpace();
    }
    if (view_ == playView)
        space_.setHeading({});
    scope_.detailed = view_ == analysisView;
    scope_.setVisible(hasScope());
    space_.setVisible(view_ == analysisView || (view_ == playView && space_.projection().valid));
    heading_.setVisible(view_ == analysisView);
    shape_.showFeatures(waveMask_, WaveControls::measuredIn(sound_), view_ == analysisView);
    shape_.setVisible(view_ == analysisView || (view_ == playView && shape_.hasKnobs()));
    for (auto& element : elements_)
        element->setVisible(view_ == analysisView);
    for (auto* c : std::initializer_list<juce::Component*>{&layerSelect_, &influence_, &layerState_,
                                                           &exploration_, &xAxis_, &yAxis_})
        c->setVisible(view_ == controlsView);
    updateControlVisibility();
    for (auto* c : std::initializer_list<juce::Component*>{&primitives_, &parameterViewport_,
                                                           &routingViewport_, &paramHeader_, &routeHeader_,
                                                           &rawPrevious_, &rawNext_, &newRoute_})
        c->setVisible(view_ == instancesView);
    for (auto* c :
         std::initializer_list<juce::Component*>{&addRoute_, &removeRoute_, &sourceKind_, &sourceElement_,
                                                 &routeDestination_, &routeWeight_, &routeWeightsTensor_})
        c->setVisible(view_ == instancesView && routeFormOpen_);
    for (auto* c : std::initializer_list<juce::Component*>{&matrixViewport_, &mappingLayer_, &expert_})
        c->setVisible(view_ == tensorView);
    for (auto* c :
         std::initializer_list<juce::Component*>{&matrixSelection_, &matrixValue_, &setMatrix_, &capacity_,
                                                 &reach_})
        c->setVisible(view_ == tensorView && !expertOpen_);
    capacity_.setVisible((view_ == tensorView && !expertOpen_) || view_ == engineView);
    for (auto* c :
         std::initializer_list<juce::Component*>{&document_, &inspection_, &tensorValues_, &tensorSelect_,
                                                 &apply_, &exportJSON_, &importModel_, &compose_})
        c->setVisible(view_ == tensorView && expertOpen_);
    showDocument();
    for (auto* c : std::initializer_list<juce::Component*>{
             &theme_, &refresh_, &folder_, &exportTheme_, &importTheme_, &accent_, &gesture_, &showKeyboard_})
        c->setVisible(view_ == settingsView);
    for (auto* c : {&precision_, &resources_, &hostPrecision_})
        c->setVisible(view_ == engineView);
    processor_.uiSettings().setProperty("view", view_, nullptr);
    resized();
    repaint();
}
void Editor::showStatus(const juce::String& text, bool error)
{
    status_.setColour(juce::Label::textColourId, error ? look_.theme().warn : look_.theme().text2);
    status_.setText(text, juce::dontSendNotification);
}
void Editor::applyTheme()
{
    const auto ids = alfa::ui::Theme::builtInIds();
    const auto index = juce::jlimit(0, ids.size() - 1, theme_.getSelectedId() - 1);
    auto chosen = alfa::ui::Theme::builtIn(ids[index]);
    const auto custom = processor_.uiSettings().getProperty("custom_theme", "").toString();
    if (custom.isNotEmpty())
        chosen = alfa::ui::Theme::fromJson(custom);
    const auto accent = processor_.uiSettings().getProperty("accent", "").toString();
    if (accent.isNotEmpty())
        chosen.accent = juce::Colour::fromString("ff" + accent.removeCharacters("#"));
    look_.setTheme(chosen);
    processor_.uiSettings().setProperty("theme", ids[index], nullptr);
    // Labels inside combo boxes and value text copy their colours when built; rebuild them in the new theme.
    sendLookAndFeelChange();
}
void Editor::refreshLibrary()
{
    juce::String error;
    store_->refresh(error);
    library_.setButtonText(PresetStore::presetName(processor_.document()));
    if (error.isNotEmpty())
        showStatus(error, true);
}
void Editor::openLibrary()
{
    if (libraryDialog_)
    {
        libraryDialog_->toFront(true);
        return;
    }
    refreshLibrary();
    std::vector<SoundLibraryPanel::Entry> entries;
    for (const auto& program : factoryPrograms())
        entries.push_back({js(program.id), js(program.name), js(program.category), {}, js(program.document)});
    for (const auto& entry : store_->entries())
        entries.push_back({entry.id, entry.name, entry.category, entry.file, {}});
    auto safe = juce::Component::SafePointer<Editor>(this);
    juce::DialogWindow::LaunchOptions options;
    options.dialogTitle = "Sound library";
    options.dialogBackgroundColour = look_.theme().bg;
    options.escapeKeyTriggersCloseButton = true;
    options.useNativeTitleBar = true;
    options.resizable = false;
    options.componentToCentreAround = this;
    options.content.setOwned(new SoundLibraryPanel(
        std::move(entries),
        [safe](const juce::String& document, juce::String& error)
        {
            if (!safe)
            {
                error = "Editor closed";
                return false;
            }
            if (!safe->processor_.loadPresetJSON(document, error))
                return false;
            safe->refreshSound();
            safe->showStatus("Loaded configuration: " + PresetStore::presetName(safe->processor_.document()));
            return true;
        },
        &look_.theme()));
    libraryDialog_ = options.launchAsync();
}
void Editor::savePreset()
{
    saveDialog_ = std::make_unique<juce::AlertWindow>(
        "Save sound", "Store the current tensor sound and all control mappings.",
        juce::MessageBoxIconType::NoIcon);
    saveDialog_->addTextEditor("name", PresetStore::presetName(processor_.document()), "Name");
    saveDialog_->addTextEditor("category", PresetStore::presetCategory(processor_.document()), "Category");
    saveDialog_->addButton("Save new", 1, juce::KeyPress(juce::KeyPress::returnKey));
    saveDialog_->addButton("Cancel", 0, juce::KeyPress(juce::KeyPress::escapeKey));
    auto safe = juce::Component::SafePointer<Editor>(this);
    saveDialog_->enterModalState(
        true,
        juce::ModalCallbackFunction::create(
            [safe](int result)
            {
                if (!safe || result != 1)
                    return;
                juce::String error;
                const auto name = safe->saveDialog_->getTextEditorContents("name");
                const auto category = safe->saveDialog_->getTextEditorContents("category");
                if (safe->store_->save(name, category, safe->processor_.document(), error))
                {
                    safe->refreshLibrary();
                    safe->showStatus("Saved " + name);
                }
                else
                    safe->showStatus(error, true);
            }),
        false);
}
void Editor::openPreset()
{
    chooser_ = std::make_unique<juce::FileChooser>("Open sound tensor preset", store_->directory(), "*.json");
    auto safe = juce::Component::SafePointer<Editor>(this);
    chooser_->launchAsync(
        juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
        [safe](const juce::FileChooser& c)
        {
            if (safe && c.getResult().existsAsFile())
            {
                juce::String error;
                if (safe->processor_.loadPresetJSON(c.getResult().loadFileAsString(), error))
                {
                    safe->refreshSound();
                    safe->showStatus("Loaded " + c.getResult().getFileNameWithoutExtension());
                }
                else
                    safe->showStatus(error, true);
            }
        });
}
void Editor::captureSnapshot(int index)
{
    selectedSnapshot_ = juce::jlimit(0, 1, index);
    auto& snapshot = snapshots_[static_cast<size_t>(selectedSnapshot_)];
    snapshot.document = processor_.document();
    for (size_t i = 0; i < snapshotIds.size(); ++i)
        if (auto* p = processor_.parameters().getRawParameterValue(snapshotIds[i]))
            snapshot.controls[i] = p->load();
    snapshot.valid = true;
    a_.setToggleState(selectedSnapshot_ == 0, juce::dontSendNotification);
    b_.setToggleState(selectedSnapshot_ == 1, juce::dontSendNotification);
    showStatus("Captured snapshot " + juce::String(selectedSnapshot_ == 0 ? "A" : "B"));
}
void Editor::recallSnapshot(int index)
{
    selectedSnapshot_ = juce::jlimit(0, 1, index);
    const auto& snapshot = snapshots_[static_cast<size_t>(selectedSnapshot_)];
    if (!snapshot.valid)
    {
        captureSnapshot(index);
        return;
    }
    juce::String error;
    if (!processor_.loadJSON(snapshot.document, error))
    {
        showStatus(error, true);
        return;
    }
    for (size_t i = 0; i < snapshotIds.size(); ++i)
        processor_.setParameterValue(snapshotIds[i], snapshot.controls[i]);
    a_.setToggleState(index == 0, juce::dontSendNotification);
    b_.setToggleState(index == 1, juce::dontSendNotification);
    refreshSound();
    showStatus("Snapshot " + juce::String(index == 0 ? "A" : "B"));
}
void Editor::showDocument()
{
    // The text box takes seconds to lay out a long document, so it is filled only once someone can read it.
    if (!documentStale_ || view_ != tensorView || !expertOpen_)
        return;
    document_.setText(js(sound_.dump(2)), false);
    documentStale_ = false;
}
void Editor::refreshSound()
{
    try
    {
        sound_ = nlohmann::json::parse(processor_.document().toStdString());
        updateShapeVisibility();
        documentStale_ = true;
        showDocument();
        precision_.setText(processor_.scalarBytes() == 8 ? "Uniform DSP precision: float64"
                                                         : "Uniform DSP precision: float32",
                           juce::dontSendNotification);
        revision_ = processor_.programRevision.load();
        telemetryMark_ = processor_.telemetryBlocks.load(std::memory_order_acquire);
        // Groups (one per primitive, voices together) come first: the instance list and parameters use them.
        rebuildElements();
        selectedPrimitive_ = juce::jlimit(0, static_cast<int>(groups_.size()), selectedPrimitive_);
        primitives_.updateContent();
        primitives_.selectRow(selectedPrimitive_, true, false);
        refreshing_ = true;
        const auto level = layerSelect_.getSelectedId(), matrixLayer = mappingLayer_.getSelectedId();
        layerSelect_.clear(juce::dontSendNotification);
        mappingLayer_.clear(juce::dontSendNotification);
        const auto layers = sound_.value("control_layers", nlohmann::json::array());
        for (size_t i = 0; i < layers.size(); ++i)
        {
            layerSelect_.addItem("Layer " + juce::String(static_cast<int>(i)), static_cast<int>(i) + 1);
            mappingLayer_.addItem("Layer " + juce::String(static_cast<int>(i)) + " matrix",
                                  static_cast<int>(i) + 1);
        }
        layerSelect_.setSelectedId(juce::jlimit(1, juce::jmax(1, static_cast<int>(layers.size())), level),
                                   juce::dontSendNotification);
        mappingLayer_.setSelectedId(
            layers.empty() ? 0 : juce::jlimit(1, static_cast<int>(layers.size()), matrixLayer),
            juce::dontSendNotification);
        refreshing_ = false;
        highLayer_ = juce::jmax(0, layerSelect_.getSelectedId() - 1);
        const auto highest = layers.empty() ? size_t(0) : layers.at(0).at("values").size();
        refreshing_ = true;
        const auto previousX = xAxis_.getSelectedId(), previousY = yAxis_.getSelectedId();
        xAxis_.clear(juce::dontSendNotification);
        yAxis_.clear(juce::dontSendNotification);
        for (size_t i = 0; i < juce::jmin(size_t(8), highest); ++i)
        {
            const auto title = controlName(0, i);
            xAxis_.addItem(title, static_cast<int>(i) + 1);
            yAxis_.addItem(title, static_cast<int>(i) + 1);
        }
        const auto capacity = static_cast<int>(juce::jmin(size_t(8), highest));
        xAxis_.setSelectedId(capacity ? juce::jlimit(1, capacity, previousX) : 0, juce::dontSendNotification);
        yAxis_.setSelectedId(capacity ? juce::jlimit(1, capacity, previousY) : 0, juce::dontSendNotification);
        exploration_.xId = "x" + juce::String(juce::jmax(0, xAxis_.getSelectedId() - 1));
        exploration_.xName = xAxis_.getText();
        exploration_.yId = "x" + juce::String(juce::jmax(0, yAxis_.getSelectedId() - 1));
        exploration_.yName = yAxis_.getText();
        refreshing_ = false;
        rebuildParameters();
        rebuildRoutes();
        rebuildLayers();
        rebuildHighControls();
        refreshTensor();
        refreshSpace();
        std::vector<LayerStateView::Layer> stateLayers;
        for (const auto& layer : sound_.value("control_layers", nlohmann::json::array()))
        {
            auto& state = stateLayers.emplace_back();
            for (const auto& range : layer.at("ranges"))
                state.ranges.push_back({range.at(0).get<double>(), range.at(1).get<double>()});
            for (const auto& value : layer.at("values"))
                state.values.push_back(value.get<double>());
        }
        layerState_.setLayers(std::move(stateLayers));
        library_.setButtonText(PresetStore::presetName(processor_.document()));
        chooseView(view_);
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
juce::String Editor::parameterLabel(size_t index) const
{
    if (sound_.contains("parameter_metadata"))
        for (const auto& meta : sound_["parameter_metadata"])
            if (meta.value("index", size_t(-1)) == index)
                return "X[raw," + juce::String(static_cast<int>(index)) + "]  " +
                       js(meta.value("name", std::string{}));
    return "X[raw," + juce::String(static_cast<int>(index)) + "]";
}
juce::String Editor::parameterName(size_t index) const
{
    if (sound_.contains("parameter_metadata"))
        for (const auto& meta : sound_["parameter_metadata"])
            if (meta.value("index", size_t(-1)) == index)
                if (const auto name = meta.value("name", std::string{}); !name.empty())
                    return js(name);
    return "X[raw," + juce::String(static_cast<int>(index)) + "]";
}
juce::String Editor::controlName(size_t layer, size_t index) const
{
    const auto layers = sound_.value("control_layers", nlohmann::json::array());
    if (layer < layers.size())
        if (const auto labels = layers[layer].value("labels", nlohmann::json::array()); index < labels.size())
            if (const auto name = labels[index].get<std::string>(); !name.empty())
                return js(name);
    return "X[" + juce::String(static_cast<int>(layer)) + "," + juce::String(static_cast<int>(index)) + "]";
}
juce::String Editor::macroName(size_t layer, size_t index) const
{
    const auto name = controlName(layer, index);
    const auto coordinate =
        "X[" + juce::String(static_cast<int>(layer)) + "," + juce::String(static_cast<int>(index)) + "]";
    return name == coordinate ? "Macro " + juce::String(static_cast<int>(index) + 1) : name;
}
juce::String Editor::controlLabel(size_t layer, size_t index) const
{
    // A user name with its coordinate, where both help (selections, tooltips).
    const auto coordinate =
        "X[" + juce::String(static_cast<int>(layer)) + "," + juce::String(static_cast<int>(index)) + "]";
    const auto name = controlName(layer, index);
    return name == coordinate ? coordinate : name + "  " + coordinate;
}
void Editor::renameControl(size_t layer, size_t index, const juce::String& name)
{
    try
    {
        if (name.getNumBytesAsUTF8() > 64)
            throw std::invalid_argument("Control names are limited to 64 bytes");
        auto data = nlohmann::json::parse(processor_.document().toStdString());
        auto& entry = data.at("control_layers").at(layer);
        const auto count = entry.at("values").size();
        auto labels = entry.value("labels", nlohmann::json::array());
        labels.get_ref<nlohmann::json::array_t&>().resize(count, "");
        // The default X[layer,index] is not stored; clearing every name removes the field.
        const auto coordinate =
            "X[" + juce::String(static_cast<int>(layer)) + "," + juce::String(static_cast<int>(index)) + "]";
        labels.at(index) = name == coordinate ? std::string{} : string(name);
        if (std::all_of(labels.begin(), labels.end(),
                        [](const nlohmann::json& l) { return l.get<std::string>().empty(); }))
            entry.erase("labels");
        else
            entry["labels"] = std::move(labels);
        juce::String error;
        if (changeDocument(std::move(data), error))
            showStatus(name.isEmpty() ? coordinate + " uses its default name" : coordinate + " renamed");
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
void Editor::focusControl(int index)
{
    if (focusedControl_ == index)
        return;
    focusedControl_ = index;
    refreshInfluence();
}
void Editor::refreshInfluence()
{
    // Compose the authored matrices from the focused control down to the bottom parameters.
    // This is the linear sensitivity; clamps between layers can only reduce it.
    influenceInput_.clear();
    influenceWeights_.clear();
    try
    {
        const auto layers = sound_.value("control_layers", nlohmann::json::array());
        const auto layer = static_cast<size_t>(highLayer_);
        if (layer >= layers.size() || layers[layer].at("values").empty())
        {
            influence_.setGroups("No control layer", {}, 0);
            return;
        }
        const auto sources = layers[layer].at("values").size();
        focusedControl_ = juce::jlimit(0, static_cast<int>(sources) - 1, focusedControl_);
        std::vector<double> vector(sources, 0.0);
        vector[static_cast<size_t>(focusedControl_)] = 1;
        for (size_t i = layer; i < layers.size(); ++i)
        {
            if (i + 1 == layers.size())
                influenceInput_ = vector;
            const auto& matrix = layers[i].at("matrix");
            const auto rows = matrix.at("shape").at(0).get<size_t>();
            const auto columns = matrix.at("shape").at(1).get<size_t>();
            const auto& values = matrix.at("values");
            std::vector<double> next(rows, 0.0);
            for (size_t d = 0; d < rows; ++d)
                for (size_t s = 0; s < columns && s < vector.size(); ++s)
                    if (std::abs(vector[s]) > 0.0)
                        next[d] += values.at(d * columns + s).get<double>() * vector[s];
            vector = std::move(next);
        }
        influenceWeights_ = vector;
        const auto locks = sound_.value("parameter_locks", nlohmann::json::array());
        // Group by name pattern: voices merge into one row, indices into one profile.
        std::vector<InfluenceView::Group> groups;
        std::map<juce::String, size_t> byKey;
        std::vector<std::map<int, size_t>> columnOf;
        std::vector<std::set<int>> voicesOf;
        int reached = 0;
        for (size_t i = 0; i < vector.size(); ++i)
        {
            if (std::abs(vector[i]) <= 1e-12)
                continue;
            ++reached;
            const auto pattern = namePattern(parameterName(i));
            const auto unit = parameterUnit(i);
            const auto key = pattern.key + "|" + unit;
            if (!byKey.count(key))
            {
                byKey[key] = groups.size();
                groups.push_back({pattern.display, unit, 1, {}, {}});
                columnOf.emplace_back();
                voicesOf.emplace_back();
            }
            const auto g = byKey[key];
            auto& group = groups[g];
            if (!columnOf[g].count(pattern.index))
            {
                columnOf[g][pattern.index] = group.columns.size();
                group.indices.push_back(pattern.index);
                group.columns.emplace_back();
            }
            group.columns[columnOf[g][pattern.index]].push_back(
                {i, vector[i], i < locks.size() && locks[i].get<int>() != 0});
            voicesOf[g].insert(pattern.voice);
        }
        for (size_t g = 0; g < groups.size(); ++g)
        {
            auto& group = groups[g];
            group.voices = static_cast<int>(voicesOf[g].size());
            // Columns in index order.
            std::vector<size_t> order(group.columns.size());
            std::iota(order.begin(), order.end(), size_t{0});
            std::sort(order.begin(), order.end(),
                      [&](size_t a, size_t b) { return group.indices[a] < group.indices[b]; });
            InfluenceView::Group sorted{group.name, group.unit, group.voices, {}, {}};
            for (const auto k : order)
            {
                sorted.indices.push_back(group.indices[k]);
                sorted.columns.push_back(std::move(group.columns[k]));
            }
            group = std::move(sorted);
        }
        const auto strength = [](const InfluenceView::Group& group)
        {
            double largest = 0;
            for (const auto& column : group.columns)
                for (const auto& member : column)
                    largest = juce::jmax(largest, std::abs(member.weight));
            return largest;
        };
        std::stable_sort(groups.begin(), groups.end(),
                         [&](const auto& a, const auto& b) { return strength(a) > strength(b); });
        influence_.setGroups(controlName(layer, static_cast<size_t>(focusedControl_)), std::move(groups), reached);
    }
    catch (const std::exception& e)
    {
        influence_.setGroups("Influence unavailable", {}, 0);
        showStatus(e.what(), true);
    }
}
void Editor::applyInfluence(const std::vector<std::pair<size_t, double>>& edits)
{
    // Change the focused control's composed weight on each parameter with the smallest change to the last
    // matrix: its row moves along the vector that reaches that matrix from the focused control. When the
    // focused control is in the last layer that is exactly its own coefficient.
    try
    {
        auto data = nlohmann::json::parse(processor_.document().toStdString());
        auto& layers = data.at("control_layers");
        if (layers.empty() || influenceInput_.empty())
            return;
        auto& matrix = layers.at(layers.size() - 1).at("matrix");
        const auto columns = matrix.at("shape").at(1).get<size_t>();
        double norm = 0;
        for (const auto v : influenceInput_)
            norm += v * v;
        if (norm <= 0 || influenceInput_.size() != columns)
            return;
        auto& values = matrix.at("values");
        for (const auto& [parameter, weight] : edits)
        {
            if (parameter >= influenceWeights_.size())
                continue;
            const auto change = weight - influenceWeights_[parameter];
            for (size_t s = 0; s < columns; ++s)
                if (std::abs(influenceInput_[s]) > 0.0)
                    values.at(parameter * columns + s) =
                        values.at(parameter * columns + s).get<double>() + change * influenceInput_[s] / norm;
        }
        juce::String error;
        if (changeDocument(std::move(data), error))
            showStatus("Changed what " + controlName(static_cast<size_t>(highLayer_),
                                                     static_cast<size_t>(focusedControl_)) +
                       " reaches in " + juce::String(static_cast<int>(edits.size())) + " parameters");
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
void Editor::stepSound(int direction)
{
    // Factory programs first, then the user's library, in the same order as the library window.
    std::vector<std::pair<juce::String, juce::String>> sounds;
    for (const auto& program : factoryPrograms())
        sounds.push_back({js(program.name), js(program.document)});
    for (const auto& entry : store_->entries())
        sounds.push_back({entry.name, {}});
    if (sounds.empty())
        return;
    const auto current = PresetStore::presetName(processor_.document());
    int index = -1;
    for (size_t i = 0; i < sounds.size(); ++i)
        if (sounds[i].first == current)
            index = static_cast<int>(i);
    const auto count = static_cast<int>(sounds.size());
    const auto target = static_cast<size_t>(index < 0 ? (direction > 0 ? 0 : count - 1)
                                                      : (index + direction + count) % count);
    auto document = sounds[target].second;
    if (document.isEmpty())
        document = store_->entries()[target - factoryPrograms().size()].file.loadFileAsString();
    juce::String error;
    if (processor_.loadPresetJSON(document, error))
    {
        refreshSound();
        showStatus("Loaded " + sounds[target].first);
    }
    else
        showStatus(error, true);
}
void Editor::syncMode()
{
    const auto mode = juce::jlimit(0, 2, processor_.mode.load());
    for (size_t i = 0; i < modes_.size(); ++i)
        modes_[i].setToggleState(static_cast<int>(i) == mode, juce::dontSendNotification);
}
juce::String Editor::parameterUnit(size_t index) const
{
    if (sound_.contains("parameter_metadata"))
        for (const auto& meta : sound_["parameter_metadata"])
            if (meta.value("index", size_t(-1)) == index)
                return js(meta.value("unit", std::string{}));
    return "value";
}
std::optional<std::array<double, 3>> Editor::parameterRange(size_t index) const
{
    if (sound_.contains("parameter_metadata"))
        for (const auto& meta : sound_["parameter_metadata"])
            if (meta.value("index", size_t(-1)) == index && meta.contains("min") && meta.contains("max"))
            {
                const auto low = meta["min"].get<double>(), high = meta["max"].get<double>(),
                           step = meta.value("step", 0.0);
                if (std::isfinite(low) && std::isfinite(high) && low < high && std::isfinite(step) &&
                    step >= 0)
                    return std::array<double, 3>{low, high, step};
            }
    return std::nullopt;
}
int Editor::getNumRows()
{
    // "All parameters", then one row per primitive with its voices together.
    return static_cast<int>(groups_.size()) + 1;
}
void Editor::paintListBoxItem(int row, juce::Graphics& g, int width, int height, bool selected)
{
    // One card per instance: family colour, title, primitive, activation and the live output level.
    const auto& t = look_.theme();
    auto card = juce::Rectangle<float>(3, 3, static_cast<float>(width - 6), static_cast<float>(height - 6));
    g.setColour(selected ? t.accent.withAlpha(0.10f) : alfa::ui::visuals::screenColour(t));
    g.fillRoundedRectangle(card, 6);
    if (selected)
    {
        g.setColour(t.accent.withAlpha(0.7f));
        g.drawRoundedRectangle(card, 6, 1);
    }
    // Tall cards add a profile: each parameter's authored value as a fraction of its range.
    const auto tall = height >= 84;
    const auto& values = sound_["tensors"]["parameters"]["values"];
    const auto fraction = [&](size_t d)
    {
        if (d >= values.size() || d >= parameterRanges_.size() || !values[d].is_number())
            return 0.0f;
        const auto [low, high] = parameterRanges_[d];
        return high > low ? static_cast<float>(juce::jlimit(0.0, 1.0, (values[d].get<double>() - low) / (high - low)))
                          : 0.0f;
    };
    const auto profile = [&](juce::Rectangle<float> area, const std::vector<std::pair<float, juce::Colour>>& bars)
    {
        g.setColour(t.bg.withAlpha(0.5f));
        g.fillRoundedRectangle(area, 4);
        if (bars.empty())
            return;
        auto inner = area.reduced(6, 5);
        const auto step = inner.getWidth() / static_cast<float>(bars.size());
        const auto width = juce::jmax(1.0f, juce::jmin(step - juce::jmin(2.0f, step * 0.3f), 10.0f));
        for (size_t i = 0; i < bars.size(); ++i)
        {
            const auto x = inner.getX() + step * static_cast<float>(i) + (step - width) / 2;
            const auto h = juce::jmax(1.0f, inner.getHeight() * bars[i].first);
            g.setColour(bars[i].second.withAlpha(0.8f));
            g.fillRoundedRectangle(x, inner.getBottom() - h, width, h, juce::jmin(1.5f, width / 2));
        }
    };
    if (row == 0)
    {
        auto text = card.reduced(14, tall ? 9.0f : 0.0f);
        auto top = tall ? text.removeFromTop(18) : text;
        g.setColour(selected ? t.accent : t.text);
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(13, true));
        g.drawText("All parameters", top.toNearestInt(), juce::Justification::centredLeft);
        g.setColour(t.text2);
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11));
        g.drawText(juce::String(static_cast<int>(values.size())) + " raw", top.toNearestInt(),
                   juce::Justification::centredRight);
        if (!tall)
            return;
        size_t instances = 0;
        for (const auto& group : groups_)
            instances += group.members.size();
        g.drawText(juce::String(static_cast<int>(groups_.size())) + " groups  ·  " +
                       juce::String(static_cast<int>(instances)) + " instances  ·  values in their ranges",
                   text.removeFromTop(16), juce::Justification::centredLeft, true);
        // Every parameter in tensor order, coloured by its group.
        std::vector<std::pair<float, juce::Colour>> bars(values.size(), {0.0f, t.text2});
        for (size_t d = 0; d < bars.size(); ++d)
            bars[d].first = fraction(d);
        for (const auto& group : groups_)
            for (const auto& member : group.members)
                for (size_t q = 0; q < member.count && member.offset + q < bars.size(); ++q)
                    bars[member.offset + q].second = familyColour(t, group.primitive);
        profile(text.withTrimmedTop(6), bars);
        return;
    }
    if (static_cast<size_t>(row - 1) >= groups_.size())
        return;
    try
    {
        const auto& group = groups_[static_cast<size_t>(row - 1)];
        const auto& activations = sound_.at("tensors").at("activation").at("values");
        double first = 0;
        bool same = true, any = false;
        for (size_t k = 0; k < group.members.size(); ++k)
        {
            const auto value = activations.at(sound_.at("instances")
                                                  .at(group.members[k].index)
                                                  .at("activation")
                                                  .get<size_t>())
                                   .get<double>();
            if (k == 0)
                first = value;
            same = same && std::abs(value - first) < 1e-12;
            any = any || std::abs(value) > 0.0;
        }
        const auto colour = familyColour(t, group.primitive);
        g.setColour(any ? colour : colour.withAlpha(0.3f));
        g.fillRoundedRectangle(card.withWidth(4).translated(1, 0).reduced(0, 4), 2);
        auto text = card.reduced(14, 7);
        auto top = text.removeFromTop(18);
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(13, true));
        g.setColour(any ? (selected ? t.accent : t.text) : t.text2);
        const auto titleWidth = juce::GlyphArrangement::getStringWidth(g.getCurrentFont(), group.title) + 6;
        g.drawText(group.title, top.removeFromLeft(juce::jmin(titleWidth, top.getWidth() - 90)),
                   juce::Justification::centredLeft, true);
        if (group.members.size() > 1)
        {
            g.setColour(t.text2);
            g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11));
            g.drawText(juce::String(juce::CharPointer_UTF8("\xc3\x97")) + juce::String(static_cast<int>(group.members.size())),
                       top, juce::Justification::centredLeft);
        }
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11, true));
        g.setColour(any ? t.text : t.text2);
        g.drawText(!any ? juce::String("off") : same ? "active " + compactText(first) : juce::String("active, varies"),
                   top, juce::Justification::centredRight);
        g.setFont(alfa::ui::AlfaLookAndFeel::labelFont(11));
        g.setColour(colour.interpolatedWith(t.text2, 0.35f));
        g.drawText(group.primitive + "  ·  " + juce::String(static_cast<int>(group.members.front().count)) +
                       " parameters" + (group.members.size() > 1 ? " each" : ""),
                   text.removeFromTop(16), juce::Justification::centredLeft, true);
        // Each voice's live output level in the last block, on a 60 dB scale.
        auto meters = text.removeFromBottom(5);
        if (tall)
        {
            // The group's parameters in order, averaged over its voices.
            std::vector<std::pair<float, juce::Colour>> bars;
            for (size_t q = 0; q < group.members.front().count; ++q)
            {
                float sum = 0;
                for (const auto& member : group.members)
                    sum += fraction(member.offset + q);
                bars.push_back({sum / static_cast<float>(group.members.size()), colour});
            }
            profile(text.withTrimmedTop(6).withTrimmedBottom(8), bars);
        }
        const auto count = static_cast<float>(group.members.size());
        const auto meterWidth = (meters.getWidth() - 3.0f * (count - 1)) / count;
        for (size_t k = 0; k < group.members.size(); ++k)
        {
            const auto meter = meters.withX(meters.getX() + static_cast<float>(k) * (meterWidth + 3)).withWidth(meterWidth);
            g.setColour(alfa::ui::visuals::screenColour(t));
            g.fillRoundedRectangle(meter, 2.5f);
            const auto index = group.members[k].index;
            if (telemetryFresh() && index < processor_.instanceLevels.size())
            {
                const auto level = levelFraction(processor_.instanceLevels[index].load(std::memory_order_relaxed));
                g.setColour(colour);
                g.fillRoundedRectangle(meter.withWidth(meter.getWidth() * level), 2.5f);
            }
        }
    }
    catch (const std::exception&)
    {
    }
}
void Editor::selectedRowsChanged(int row)
{
    selectedPrimitive_ = juce::jmax(0, row);
    rawPage_ = 0;
    rebuildParameters();
    rebuildRoutes();
}
void Editor::rebuildParameters()
{
    parameterRows_.clear();
    parameterRowIndex_.clear();
    parameterLiveColour_.clear();
    try
    {
        // The live mark takes the colour of the strongest relationship into the parameter; parameters moved
        // only by control layers use the modulation colour.
        std::map<size_t, std::pair<double, juce::String>> strongest;
        for (const auto& route : sound_.value("projections", nlohmann::json::array()))
        {
            const auto target = route.at("parameter_element").get<size_t>();
            const auto weight = std::abs(sound_.at("tensors")
                                             .at(route.at("weights").get<std::string>())
                                             .at("values")
                                             .at(route.at("weight_element").get<size_t>())
                                             .get<double>());
            if (!strongest.count(target) || weight > strongest[target].first)
                strongest[target] = {weight, js(route.at("source").get<std::string>())};
        }
        const auto& values = sound_.at("tensors").at("parameters").at("values");
        size_t start = 0, count = values.size();
        if (selectedPrimitive_ > 0 && static_cast<size_t>(selectedPrimitive_ - 1) < groups_.size())
        {
            rebuildGroupParameters(groups_[static_cast<size_t>(selectedPrimitive_ - 1)], strongest);
            return;
        }
        rawPage_ = juce::jlimit(0, juce::jmax(0, static_cast<int>((count + 63) / 64) - 1), rawPage_);
        const auto begin = start + static_cast<size_t>(rawPage_) * 64;
        const auto end = juce::jmin(start + count, begin + 64);
        const auto locks = sound_.value("parameter_locks", nlohmann::json::array());
        for (size_t index = begin; index < end && index < values.size(); ++index)
        {
            const auto locked = index < locks.size() && locks[index].get<int>() != 0;
            auto row = std::make_unique<NumericRow>(
                parameterName(index) + "  [" + juce::String(static_cast<int>(index)) + "]",
                parameterUnit(index) == "linear" ? juce::String() : parameterUnit(index), values[index].get<double>(),
                [this, index](double v, juce::String& e)
                {
                    const auto ok = processor_.editTensorParameter(index, v, e);
                    showStatus(ok ? "Updated " + parameterLabel(index) : e, !ok);
                    return ok;
                },
                [this, index](bool lock)
                {
                    juce::String error;
                    if (!processor_.setParameterLock(index, lock, error))
                        showStatus(error, true);
                },
                locked, parameterRange(index));
            parameterContent_.addAndMakeVisible(*row);
            parameterRows_.push_back(std::move(row));
            parameterRowIndex_.push_back(static_cast<int>(index));
            parameterLiveColour_.push_back(strongest.count(index)
                                               ? sourceColour(look_.theme(), strongest[index].second)
                                               : look_.theme().mod);
        }
        paramHeader_.setText(juce::String(static_cast<int>(begin)) + "-" +
                                 juce::String(static_cast<int>(end)) + " / " +
                                 juce::String(static_cast<int>(count)) + " dimensions",
                             juce::dontSendNotification);
        rawPrevious_.setEnabled(rawPage_ > 0);
        rawNext_.setEnabled(end < start + count);
        resized();
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
void Editor::rebuildGroupParameters(const Group& group,
                                    const std::map<size_t, std::pair<double, juce::String>>& strongest)
{
    // One row per parameter of the primitive. With several voices a row moves every voice by the same
    // amount, so voices keep their offsets from each other; the value shown is the first voice's.
    const auto& values = sound_.at("tensors").at("parameters").at("values");
    const auto& activations = sound_.at("tensors").at("activation").at("values");
    std::vector<size_t> slots;
    for (const auto& member : group.members)
        slots.push_back(sound_.at("instances").at(member.index).at("activation").get<size_t>());
    const auto voices = group.members.size();
    const auto shift = [this](const juce::String& tensor, std::vector<size_t> indices, double from, double to,
                              std::optional<std::array<double, 3>> range, juce::String& error)
    {
        try
        {
            auto data = nlohmann::json::parse(processor_.document().toStdString());
            auto& target = data.at("tensors").at(string(tensor)).at("values");
            for (const auto index : indices)
            {
                auto v = target.at(index).get<double>() + (to - from);
                if (range && (*range)[1] > (*range)[0])
                    v = juce::jlimit((*range)[0], (*range)[1], v);
                target.at(index) = v;
            }
            return changeDocument(std::move(data), error);
        }
        catch (const std::exception& e)
        {
            error = e.what();
            return false;
        }
    };
    const auto varies = [&](const nlohmann::json& tensor, const std::vector<size_t>& indices)
    {
        for (const auto index : indices)
            if (std::abs(tensor.at(index).get<double>() - tensor.at(indices.front()).get<double>()) > 1e-12)
                return true;
        return false;
    };
    const auto suffix = [&](const juce::String& unit, bool differs)
    {
        juce::StringArray parts;
        if (unit.isNotEmpty() && unit != "linear")
            parts.add(unit);
        if (voices > 1 && differs)
            parts.add("differ");
        return parts.joinIntoString(" · ");
    };
    {
        const auto from = activations.at(slots.front()).get<double>();
        auto row = std::make_unique<NumericRow>(
            "Active", suffix({}, varies(activations, slots)), from,
            [this, shift, slots, from](double v, juce::String& e)
            { return shift("activation", slots, from, v, std::nullopt, e); });
        parameterContent_.addAndMakeVisible(*row);
        parameterRows_.push_back(std::move(row));
        parameterRowIndex_.push_back(-1);
        parameterLiveColour_.push_back(look_.theme().mod);
    }
    const auto locks = sound_.value("parameter_locks", nlohmann::json::array());
    for (size_t p = 0; p < group.members.front().count; ++p)
    {
        std::vector<size_t> indices;
        for (const auto& member : group.members)
            if (p < member.count)
                indices.push_back(member.offset + p);
        const auto first = indices.front();
        const auto from = values.at(first).get<double>();
        const auto range = parameterRange(first);
        bool locked = true;
        for (const auto index : indices)
            locked = locked && index < locks.size() && locks[index].get<int>() != 0;
        auto name = voices > 1 ? namePattern(parameterName(first)).withoutVoice : parameterName(first);
        name = name.substring(0, 1).toUpperCase() + name.substring(1);
        auto row = std::make_unique<NumericRow>(
            name, suffix(parameterUnit(first), varies(values, indices)), from,
            [this, shift, indices, from, range, name](double v, juce::String& e)
            {
                const auto ok = shift("parameters", indices, from, v, range, e);
                showStatus(ok ? "Updated " + name : e, !ok);
                return ok;
            },
            [this, indices](bool lock)
            {
                juce::String error;
                for (const auto index : indices)
                    if (!processor_.setParameterLock(index, lock, error))
                    {
                        showStatus(error, true);
                        return;
                    }
            },
            locked, range);
        parameterContent_.addAndMakeVisible(*row);
        parameterRows_.push_back(std::move(row));
        parameterRowIndex_.push_back(static_cast<int>(first));
        const auto it = strongest.find(first);
        parameterLiveColour_.push_back(it != strongest.end() ? sourceColour(look_.theme(), it->second.second)
                                                             : look_.theme().mod);
    }
    paramHeader_.setText(group.title + (voices > 1 ? juce::String(juce::CharPointer_UTF8("  \xc3\x97")) +
                                                         juce::String(static_cast<int>(voices)) +
                                                         ", each row moves every voice"
                                                   : juce::String()),
                         juce::dontSendNotification);
    rawPrevious_.setEnabled(false);
    rawNext_.setEnabled(false);
    resized();
}
bool Editor::changeTensor(const juce::String& category, size_t index, double value, juce::String& error)
{
    try
    {
        auto data = nlohmann::json::parse(processor_.document().toStdString());
        data.at("tensors").at(string(category)).at("values").at(index) = value;
        return changeDocument(std::move(data), error);
    }
    catch (const std::exception& e)
    {
        error = e.what();
        showStatus(error, true);
        return false;
    }
}
bool Editor::changeDocument(nlohmann::json data, juce::String& error)
{
    const auto result = processor_.editConfigurationJSON(js(data.dump(2)), error);
    if (!result)
        showStatus(error, true);
    return result;
}
juce::String Editor::sourceLabel(const nlohmann::json& route) const
{
    const auto kind = js(route.at("source").get<std::string>());
    const auto source = route.at("source_element").get<size_t>();
    if (kind == "midi")
    {
        static const std::array<juce::String, 10> names{"Pitch Hz", "Velocity", "Gate", "Duration",
                                                        "Pressure", "Bend",     "CC74", "Onset",
                                                        "Channel",  "Key"};
        return "Voice " + juce::String(static_cast<int>(source / 10)) + " / " + names[source % 10];
    }
    return kind + "[" + juce::String(static_cast<int>(source)) + "]";
}
void Editor::rebuildRoutes()
{
    if (refreshing_)
        return;
    routeRows_.clear();
    try
    {
        const auto routes = sound_.value("projections", nlohmann::json::array());
        // Show the relationships that drive the selected primitive (all of them for "All parameters").
        // Relationships that differ only by voice share one row; editing it moves every coefficient by the
        // same amount.
        std::set<size_t> targets;
        const auto all = selectedPrimitive_ <= 0 || static_cast<size_t>(selectedPrimitive_ - 1) >= groups_.size();
        if (!all)
            for (const auto& member : groups_[static_cast<size_t>(selectedPrimitive_ - 1)].members)
                for (size_t p = 0; p < member.count; ++p)
                    targets.insert(member.offset + p);
        struct Merged
        {
            juce::String source, target, tensor, kind;
            std::vector<size_t> weights;
            int count = 0;
        };
        std::vector<Merged> merged;
        std::map<juce::String, size_t> byKey;
        double scale = 1;
        size_t shown = 0;
        for (const auto& route : routes)
        {
            const auto target = route.at("parameter_element").get<size_t>();
            if (!all && !targets.count(target))
                continue;
            ++shown;
            const auto tensorName = js(route.at("weights").get<std::string>());
            const auto weight = route.at("weight_element").get<size_t>();
            scale = juce::jmax(scale, std::abs(sound_.at("tensors").at(string(tensorName)).at("values").at(weight).get<double>()));
            const auto kind = js(route.at("source").get<std::string>());
            const auto label = sourceLabel(route);
            const auto source = kind == "midi" ? label.fromFirstOccurrenceOf(" / ", false, false) : kind;
            auto targetName = namePattern(parameterName(target)).withoutVoice;
            targetName = targetName.substring(0, 1).toUpperCase() + targetName.substring(1);
            const auto key = source + "|" + targetName + "|" + tensorName;
            if (!byKey.count(key))
            {
                byKey[key] = merged.size();
                merged.push_back({source, targetName, tensorName, kind, {}, 0});
            }
            auto& entry = merged[byKey[key]];
            ++entry.count;
            if (std::find(entry.weights.begin(), entry.weights.end(), weight) == entry.weights.end())
                entry.weights.push_back(weight);
        }
        routeHeader_.setText(
            (all ? juce::String(static_cast<int>(routes.size())) + " relationships"
                 : juce::String(static_cast<int>(shown)) + " relationships drive this") +
                (merged.size() < shown ? ", " + juce::String(static_cast<int>(merged.size())) + " rows" : juce::String()),
            juce::dontSendNotification);
        for (const auto& entry : merged)
        {
            const auto& tensor = sound_.at("tensors").at(string(entry.tensor)).at("values");
            const auto from = tensor.at(entry.weights.front()).get<double>();
            bool differ = false;
            for (const auto w : entry.weights)
                differ = differ || std::abs(tensor.at(w).get<double>() - from) > 1e-12;
            juce::StringArray detail;
            if (entry.tensor != "routing")
                detail.add(entry.tensor);
            if (entry.count > 1)
                detail.add(juce::String(juce::CharPointer_UTF8("\xc3\x97")) + juce::String(entry.count) +
                           (differ ? " differ" : ""));
            auto row = std::make_unique<NumericRow>(
                entry.source + "  >  " + entry.target, detail.joinIntoString(" · "), from,
                [this, tensorName = entry.tensor, weights = entry.weights, from](double v, juce::String& e)
                {
                    try
                    {
                        auto data = nlohmann::json::parse(processor_.document().toStdString());
                        auto& values = data.at("tensors").at(string(tensorName)).at("values");
                        for (const auto w : weights)
                            values.at(w) = values.at(w).get<double>() + (v - from);
                        return changeDocument(std::move(data), e);
                    }
                    catch (const std::exception& error)
                    {
                        e = error.what();
                        return false;
                    }
                });
            row->showWeightBar(look_.theme(), scale);
            row->setIdentity(sourceColour(look_.theme(), entry.kind));
            routingContent_.addAndMakeVisible(*row);
            routeRows_.push_back(std::move(row));
        }
        const auto destination = routeDestination_.getSelectedId(), weight = routeWeight_.getSelectedId();
        routeDestination_.clear(juce::dontSendNotification);
        const auto& params = sound_.at("tensors").at("parameters").at("values");
        for (size_t i = 0; i < params.size(); ++i)
            routeDestination_.addItem(parameterLabel(i), static_cast<int>(i) + 1);
        routeDestination_.setSelectedId(
            juce::jlimit(1, juce::jmax(1, static_cast<int>(params.size())), destination),
            juce::dontSendNotification);
        routeWeight_.clear(juce::dontSendNotification);
        const auto field = routeWeightsTensor_.getSelectedId() == 2 ? "modulation" : "routing";
        const auto& weights = sound_.at("tensors").at(field).at("values");
        for (size_t i = 0; i < weights.size(); ++i)
            routeWeight_.addItem("Coefficient " + juce::String(static_cast<int>(i)) + " = " +
                                     juce::String(weights[i].get<double>(), 3),
                                 static_cast<int>(i) + 1);
        routeWeight_.setSelectedId(juce::jlimit(1, juce::jmax(1, static_cast<int>(weights.size())), weight),
                                   juce::dontSendNotification);
        addRoute_.setEnabled(!params.empty() && !weights.empty());
        removeRoute_.setEnabled(!routes.empty());
        resized();
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
void Editor::addRelationship()
{
    try
    {
        auto data = nlohmann::json::parse(processor_.document().toStdString());
        if (!data.contains("projections"))
            data["projections"] = nlohmann::json::array();
        data["projections"].push_back(
            {{"source", string(sourceKind_.getText())},
             {"source_element", static_cast<size_t>(sourceElement_.getText().getLargeIntValue())},
             {"parameter_element", routeDestination_.getSelectedId() - 1},
             {"weights", routeWeightsTensor_.getSelectedId() == 2 ? "modulation" : "routing"},
             {"weight_element", routeWeight_.getSelectedId() - 1},
             {"missing_source", "zero"}});
        juce::String error;
        showStatus(changeDocument(std::move(data), error) ? "Relationship added" : error, error.isNotEmpty());
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
void Editor::rebuildLayers()
{
    if (refreshing_)
        return;
    try
    {
        const auto layers = sound_.value("control_layers", nlohmann::json::array());
        const auto layer = static_cast<size_t>(juce::jmax(0, mappingLayer_.getSelectedId() - 1));
        if (layer < layers.size())
        {
            const auto& current = layers[layer];
            const auto sources = current.at("values").size();
            const auto destinations = current.at("matrix").at("shape").at(0).get<size_t>();
            std::vector<double> values;
            for (const auto& v : current.at("matrix").at("values"))
                values.push_back(v.get<double>());
            juce::StringArray rows, columns;
            for (size_t i = 0; i < destinations; ++i)
                rows.add(layer + 1 < layers.size() ? controlName(layer + 1, i) : parameterName(i));
            for (size_t i = 0; i < sources; ++i)
                columns.add(controlName(layer, i));
            reach_.setMatrix(values, rows, columns);
            matrix_.setMatrix(std::move(values), rows, columns);
            matrixSource_ = juce::jlimit(0, juce::jmax(0, static_cast<int>(sources) - 1), matrixSource_);
            matrixDestination_ =
                juce::jlimit(0, juce::jmax(0, static_cast<int>(destinations) - 1), matrixDestination_);
            matrix_.select(matrixSource_, matrixDestination_);
            reach_.select(matrixSource_);
            setMatrix_.setEnabled(sources > 0 && destinations > 0);
        }
        else
        {
            matrix_.setMatrix({}, {}, {});
            reach_.setMatrix({}, {}, {});
            setMatrix_.setEnabled(false);
        }
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
    refreshTensor();
    resized();
}
void Editor::selectMatrixCell(int source, int destination)
{
    matrixSource_ = source;
    matrixDestination_ = destination;
    matrix_.select(source, destination);
    reach_.select(source);
    refreshTensor();
}
std::vector<size_t> Editor::controlOrder() const
{
    // A learned ranking written by AMO Centre orders the controls, most important first.
    // Without one the order is the authored index order and nothing is called learned.
    const auto layers = sound_.value("control_layers", nlohmann::json::array());
    const auto layer = static_cast<size_t>(highLayer_);
    const auto count = layer < layers.size() ? layers[layer].at("values").size() : size_t(0);
    std::vector<size_t> order(count);
    std::iota(order.begin(), order.end(), size_t{0});
    if (indexOrder_ || layer >= layers.size() || !layers[layer].contains("ranking"))
        return order;
    const auto importance = layers[layer].at("ranking").at("importance").get<std::vector<double>>();
    if (importance.size() == count)
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return importance[a] > importance[b]; });
    return order;
}
void Editor::rebuildHighControls()
{
    highControls_.clear();
    highIndices_.clear();
    try
    {
        const auto layers = sound_.value("control_layers", nlohmann::json::array());
        const auto layer = static_cast<size_t>(highLayer_);
        size_t count = 0;
        if (layer < layers.size())
            count = layers[layer].at("values").size();
        // A learned ranking written by AMO Centre orders the controls, most important first.
        // Without one the order is the authored index order and nothing is called learned.
        std::vector<size_t> order(count);
        std::iota(order.begin(), order.end(), size_t{0});
        std::vector<double> importance;
        juce::String model;
        if (layer < layers.size() && layers[layer].contains("ranking"))
        {
            const auto& ranking = layers[layer].at("ranking");
            importance = ranking.at("importance").get<std::vector<double>>();
            model = js(ranking.value("name", std::string{}));
            if (model.isEmpty())
                model = js(ranking.at("model").get<std::string>()).substring(0, 8);
        }
        ranked_ = importance.size() == count && count > 0;
        order_.setToggleState(ranked_ && !indexOrder_, juce::dontSendNotification);
        const bool learned = ranked_ && !indexOrder_;
        if (learned)
            std::stable_sort(order.begin(), order.end(),
                             [&](size_t a, size_t b) { return importance[a] > importance[b]; });
        highPage_ = juce::jlimit(0, juce::jmax(0, static_cast<int>((count + 7) / 8) - 1), highPage_);
        const auto begin = static_cast<size_t>(highPage_) * 8, end = juce::jmin(count, begin + 8);
        highIndices_.clear();
        for (size_t position = begin; position < end; ++position)
        {
            const auto index = order[position];
            highIndices_.push_back(index);
            std::unique_ptr<juce::Component> knob;
            const auto name = controlName(layer, index);
            const auto coordinate =
                "X[" + juce::String(highLayer_) + "," + juce::String(static_cast<int>(index)) + "]";
            const auto title = view_ == playView ? macroName(layer, index)
                               : learned         ? juce::String(static_cast<int>(position) + 1) + "  " + name
                                                 : name;
            const auto raw = name == coordinate ? juce::String() : name;
            const auto focus = [this, index]
            {
                focusControl(static_cast<int>(index));
            };
            const auto rename =
                [safe = juce::Component::SafePointer<Editor>(this), layer, index](const juce::String& text)
            {
                // The rename rebuilds these knobs, so it runs after the label's own callback returns.
                juce::MessageManager::callAsync(
                    [safe, layer, index, text]
                    {
                        if (safe)
                            safe->renameControl(layer, index, text);
                    });
            };
            juce::Label* label = nullptr;
            if (layer == 0 && index < 8)
            {
                auto host = std::make_unique<ParameterKnob>(
                    processor_, "x" + juce::String(static_cast<int>(index)), title);
                host->onTouched = focus;
                label = &host->title();
                knob = std::move(host);
            }
            else
            {
                const auto& range = layers[layer].at("ranges").at(index);
                auto deep = std::make_unique<LayerKnob>(processor_, layer, index,
                                                        layers[layer].at("values").at(index).get<double>(),
                                                        range.at(0).get<double>(), range.at(1).get<double>());
                deep->onTouched = focus;
                deep->title().setText(title, juce::dontSendNotification);
                label = &deep->title();
                knob = std::move(deep);
            }
            allowRename(*label, raw, rename);
            if (view_ == playView)
                label->setTooltip("Double-click to rename");
            else if (learned)
                label->setTooltip(coordinate + "  learned importance " + compactText(importance[index]) +
                                  ". Double-click to rename");
            else if (name != coordinate)
                label->setTooltip(coordinate + ". Double-click to rename");
            addChildComponent(*knob);
            highControls_.push_back(std::move(knob));
        }
        layerState_.setPage(highLayer_, static_cast<int>(begin), static_cast<int>(end));
        const auto pages =
            juce::String(highPage_ + 1) + "/" + juce::String(static_cast<int>((count + 7) / 8));
        if (!count)
            levelHeader_.setText("This sound has no higher control layer", juce::dontSendNotification);
        else if (learned)
            levelHeader_.setText("Ranked by " + model + ": " + juce::String(static_cast<int>(begin) + 1) +
                                     "-" + juce::String(static_cast<int>(end)) + " of " +
                                     juce::String(static_cast<int>(count)) + ", page " + pages,
                                 juce::dontSendNotification);
        else
            levelHeader_.setText(juce::String(static_cast<int>(begin)) + "-" +
                                     juce::String(static_cast<int>(end) - 1) + " of " +
                                     juce::String(static_cast<int>(count)) + " controls, page " + pages,
                                 juce::dontSendNotification);
        refreshInfluence();
        pagePrevious_.setEnabled(highPage_ > 0);
        pageNext_.setEnabled(end < count);
        xAxis_.setEnabled(count > 0);
        yAxis_.setEnabled(count > 0);
        exploration_.setEnabled(count > 0);
        updateControlVisibility();
        resized();
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
void Editor::refreshTensor()
{
    if (refreshing_)
        return;
    try
    {
        const std::array<const char*, 4> fields{"routing", "parameters", "activation", "modulation"};
        const auto index = tensorSelect_.getSelectedId() - 1;
        if (index >= 0 && index < 4)
            tensorValues_.setText(js(sound_.at("tensors").at(fields[static_cast<size_t>(index)]).dump(2)),
                                  false);
        else
        {
            nlohmann::json states = nlohmann::json::array();
            for (const auto& instance : sound_.at("instances"))
                states.push_back(
                    {{"primitive", instance.at("primitive")},
                     {"clock", instance.at("clock")},
                     {"state_size", instance.value("state_size", size_t(0))},
                     {"initial_state", instance.value("initial_state", nlohmann::json::array())},
                     {"assets", instance.value("assets", nlohmann::json::array())},
                     {"input_channels", instance.value("input_channels", size_t(0))},
                     {"audio_bindings", instance.value("audio_bindings", nlohmann::json::array())}});
            tensorValues_.setText(js(states.dump(2)), false);
        }
        const auto layers = sound_.value("control_layers", nlohmann::json::array());
        const auto layer = mappingLayer_.getSelectedId() - 1, source = matrixSource_,
                   destination = matrixDestination_;
        if (layer >= 0 && static_cast<size_t>(layer) < layers.size())
        {
            const auto& matrix = layers[static_cast<size_t>(layer)].at("matrix");
            const auto rows = matrix.at("shape").at(0).get<size_t>();
            const auto columns = matrix.at("shape").at(1).get<size_t>();
            if (static_cast<size_t>(source) < columns && static_cast<size_t>(destination) < rows)
            {
                const auto value =
                    matrix.at("values")
                        .at(static_cast<size_t>(destination) * columns + static_cast<size_t>(source))
                        .get<double>();
                matrixValue_.setText(scalarText(value), false);
                matrixSelection_.setText(
                    "From  " + controlLabel(static_cast<size_t>(layer), static_cast<size_t>(source)) +
                        "\nTo  " +
                        (static_cast<size_t>(layer) + 1 < layers.size()
                             ? controlLabel(static_cast<size_t>(layer) + 1, static_cast<size_t>(destination))
                             : parameterName(static_cast<size_t>(destination))) +
                        "\n\n" +
                        (value == 0.0
                             ? juce::String("No relationship yet; enter a coefficient to add one.")
                             : juce::String(value > 0 ? "Raises" : "Lowers") + " the destination by " +
                                   compactText(std::abs(value)) + " per unit of the source."),
                    juce::dontSendNotification);
            }
        }
        else
            matrixSelection_.setText("This sound has no control layer", juce::dontSendNotification);
        const auto report = processor_.inspection();
        inspection_.setText(report, false);
        juce::String budgetSource;
        auto usage = CapacityView::parse(report, budgetSource);
        const auto precision = processor_.scalarBytes() == 8 ? "float64" : "float32";
        capacity_.setEntries(std::move(usage),
                             "Precision " + juce::String(precision) + ". Budget from " + budgetSource + ".");
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
void Editor::rebuildElements()
{
    // One element per primitive, in order of first appearance; at most five, specific views first.
    for (auto& element : elements_)
        removeChildComponent(element.get());
    elements_.clear();
    groups_.clear();
    parameterRanges_.clear();
    lastU_.clear();
    motion_.clear();
    try
    {
        const auto& instances = sound_.at("instances");
        const auto& parameters = sound_.at("tensors").at("parameters").at("values");
        for (size_t d = 0; d < parameters.size(); ++d)
        {
            const auto range = parameterRange(d);
            parameterRanges_.push_back(range ? std::array<double, 2>{(*range)[0], (*range)[1]}
                                             : std::array<double, 2>{0.0, 0.0});
        }
        std::vector<juce::String> primitives;
        for (const auto& instance : instances)
            if (const auto id = js(instance.at("primitive").get<std::string>());
                std::find(primitives.begin(), primitives.end(), id) == primitives.end())
                primitives.push_back(id);
        std::stable_partition(primitives.begin(), primitives.end(), [](const juce::String& id)
                              { return ElementView::kindOf(id) != ElementView::Kind::Generic; });
        const auto base = parameters.get<std::vector<double>>();
        for (size_t position = 0; position < primitives.size(); ++position)
        {
            const auto& id = primitives[position];
            std::vector<ElementView::Instance> members;
            for (size_t i = 0; i < instances.size(); ++i)
                if (js(instances[i].at("primitive").get<std::string>()) == id)
                    members.push_back({i, instances[i].at("parameters").at("offset").get<size_t>(),
                                       instances[i].at("parameters").at("count").get<size_t>()});
            std::vector<std::array<double, 2>> ranges;
            std::vector<juce::String> names;
            for (size_t p = 0; p < members.front().count; ++p)
            {
                const auto range = parameterRange(members.front().offset + p);
                ranges.push_back(range ? std::array<double, 2>{(*range)[0], (*range)[1]}
                                       : std::array<double, 2>{0.0, 0.0});
                names.push_back(parameterName(members.front().offset + p));
            }
            static const std::map<ElementView::Kind, juce::String> kindNames{
                {ElementView::Kind::Envelope, "Envelope"},  {ElementView::Kind::Lowpass, "Low-pass"},
                {ElementView::Kind::Partials, "Partials"},  {ElementView::Kind::Delay, "Delay"},
                {ElementView::Kind::Width, "Stereo width"}, {ElementView::Kind::Reverb, "Reverb"}};
            const auto kind = ElementView::kindOf(id);
            const auto title = kindNames.count(kind) ? kindNames.at(kind)
                               : members.size() > 1
                                   ? id.fromFirstOccurrenceOf(".", false, false).replaceCharacter('_', ' ')
                                   : instanceTitle(sound_, members.front().index);
            groups_.push_back({title.substring(0, 1).toUpperCase() + title.substring(1), id, members, names});
            if (position >= 5)
                continue;
            auto element = std::make_unique<ElementView>(
                look_, id, title.substring(0, 1).toUpperCase() + title.substring(1), members,
                std::move(ranges), std::move(names));
            element->setBase(base);
            const auto first = members.front().index;
            element->onOpen = [this, first]
            {
                openInstance(first);
            };
            element->onEdit = [this, members](const std::vector<std::pair<size_t, double>>& edits)
            {
                try
                {
                    auto data = nlohmann::json::parse(processor_.document().toStdString());
                    auto& values = data.at("tensors").at("parameters").at("values");
                    for (const auto& member : members)
                        for (const auto& [parameter, value] : edits)
                            if (parameter < member.count)
                                values.at(member.offset + parameter) = value;
                    juce::String error;
                    if (changeDocument(std::move(data), error))
                        showStatus("Updated " + juce::String(static_cast<int>(members.size())) +
                                   (members.size() == 1 ? " instance" : " instances"));
                }
                catch (const std::exception& e)
                {
                    showStatus(e.what(), true);
                }
            };
            addChildComponent(*element);
            elements_.push_back(std::move(element));
        }
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
void Editor::openInstance(size_t instance)
{
    chooseView(1);
    for (size_t g = 0; g < groups_.size(); ++g)
        for (const auto& member : groups_[g].members)
            if (member.index == instance)
                primitives_.selectRow(static_cast<int>(g) + 1);
}
std::vector<double> Editor::currentLayerValues() const
{
    // The coordinates the user edits: authored values, with the eight host controls of layer 0 as automated.
    std::vector<double> values;
    const auto layers = sound_.value("control_layers", nlohmann::json::array());
    const auto layer = static_cast<size_t>(highLayer_);
    if (layer >= layers.size())
        return values;
    values = layers[layer].at("values").get<std::vector<double>>();
    if (layer == 0)
        for (size_t i = 0; i < values.size() && i < 8; ++i)
            if (auto* raw =
                    processor_.parameters().getRawParameterValue("x" + juce::String(static_cast<int>(i))))
                values[i] = raw->load();
    return values;
}
void Editor::refreshSpace()
{
    juce::StringArray names;
    const auto layers = sound_.value("control_layers", nlohmann::json::array());
    const auto layer = static_cast<size_t>(highLayer_);
    if (layer < layers.size())
        for (size_t i = 0; i < layers[layer].at("values").size(); ++i)
            names.add(view_ == playView ? macroName(layer, i) : controlName(layer, i));
    try
    {
        space_.setProjection(projectControls(sound_, layer, [this](size_t p) { return parameterName(p); }),
                             names);
    }
    catch (const std::exception& e)
    {
        space_.setProjection({}, {});
        showStatus(e.what(), true);
    }
    space_.setValues(currentLayerValues());
}
void Editor::applySpace(const std::vector<double>& values, bool final)
{
    const auto layer = static_cast<size_t>(space_.projection().layer);
    const auto layers = sound_.value("control_layers", nlohmann::json::array());
    if (layer >= layers.size() || values.size() != layers[layer].at("values").size())
        return;
    // Host controls follow the drag; deeper coordinates are written once, when the drag ends.
    bool deeper = false;
    for (size_t i = 0; i < values.size(); ++i)
    {
        if (layer == 0 && i < 8)
        {
            if (auto* parameter =
                    processor_.parameters().getParameter("x" + juce::String(static_cast<int>(i))))
            {
                if (!spaceDragging_)
                    parameter->beginChangeGesture();
                parameter->setValueNotifyingHost(parameter->convertTo0to1(static_cast<float>(values[i])));
                if (final)
                    parameter->endChangeGesture();
            }
        }
        else if (values[i] != layers[layer].at("values").at(i).get<double>())
            deeper = true;
    }
    spaceDragging_ = !final;
    space_.setValues(values);
    if (final && deeper)
    {
        try
        {
            auto data = nlohmann::json::parse(processor_.document().toStdString());
            auto& stored = data.at("control_layers").at(layer).at("values");
            for (size_t i = layer == 0 ? 8 : 0; i < values.size(); ++i)
                stored.at(i) = values[i];
            juce::String error;
            changeDocument(std::move(data), error);
        }
        catch (const std::exception& e)
        {
            showStatus(e.what(), true);
        }
    }
}
bool Editor::telemetryFresh() const
{
    // Live values describe the loaded sound once a block has run since it was published.
    return processor_.telemetryBlocks.load(std::memory_order_acquire) > telemetryMark_ + 1;
}
std::vector<float> Editor::liveLayerValues() const
{
    std::vector<float> result;
    size_t count = 0;
    for (const auto& layer : sound_.value("control_layers", nlohmann::json::array()))
        count += layer.at("values").size();
    count = juce::jmin(count, processor_.liveLayerValues.size());
    for (size_t i = 0; i < count; ++i)
        result.push_back(processor_.liveLayerValues[i].load(std::memory_order_relaxed));
    return result;
}
void Editor::setCoefficient()
{
    try
    {
        const auto text = matrixValue_.getText().trim().toStdString();
        size_t used = 0;
        const auto value = std::stod(text, &used);
        if (used != text.size() || !std::isfinite(value))
            throw std::invalid_argument("Enter a finite coefficient");
        auto data = nlohmann::json::parse(processor_.document().toStdString());
        auto& matrix =
            data.at("control_layers").at(static_cast<size_t>(mappingLayer_.getSelectedId() - 1)).at("matrix");
        const auto columns = matrix.at("shape").at(1).get<size_t>();
        const auto offset =
            static_cast<size_t>(matrixDestination_) * columns + static_cast<size_t>(matrixSource_);
        matrix.at("values").at(offset) = value;
        juce::String error;
        if (changeDocument(std::move(data), error))
            showStatus("Layer coefficient updated");
    }
    catch (const std::exception& e)
    {
        showStatus(e.what(), true);
    }
}
void Editor::updateHeading(const std::vector<double>& parameters)
{
    // The heading is a short step along the direction the controls of this layer moved in the last moment
    // (by hand, automation or the sound space); with no recent movement, along the strongest direction.
    // The step is linear through the authored matrices and clamped to every range, as the runtime would.
    const auto& projection = space_.projection();
    const auto values = currentLayerValues();
    const auto n = values.size();
    if (!projection.valid || n != projection.half.size() || projection.perUnit.empty())
    {
        for (auto& element : elements_)
            element->setHeading({});
        space_.setHeading({});
        heading_.setRows({}, {});
        return;
    }
    std::vector<double> u(n);
    for (size_t i = 0; i < n; ++i)
        u[i] = projection.half[i] > 0 ? (values[i] - projection.mid[i]) / projection.half[i] : 0.0;
    const auto now = juce::Time::getMillisecondCounterHiRes();
    if (lastU_.size() == n && motion_.size() == n)
    {
        double moved = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const auto d = u[i] - lastU_[i];
            motion_[i] = motion_[i] * 0.85 + d;
            moved += d * d;
        }
        if (moved > 1e-12)
            motionTime_ = now;
    }
    else
        motion_.assign(n, 0.0);
    lastU_ = u;
    double norm = 0;
    for (const auto m : motion_)
        norm += m * m;
    norm = std::sqrt(norm);
    std::vector<double> direction;
    juce::String source;
    if (now - motionTime_ < 1500 && norm > 1e-6)
    {
        direction = motion_;
        for (auto& d : direction)
            d /= norm;
        size_t strongest = 0;
        for (size_t i = 1; i < n; ++i)
            if (std::abs(direction[i]) > std::abs(direction[strongest]))
                strongest = i;
        source = direction[strongest] * direction[strongest] > 0.8
                     ? "following " + controlName(projection.layer, strongest) +
                           (direction[strongest] > 0 ? " up" : " down")
                     : juce::String("following your movement");
    }
    else
    {
        direction = projection.first;
        source = "along the strongest direction";
    }
    std::vector<double> du(n);
    for (size_t i = 0; i < n; ++i)
        du[i] = juce::jlimit(-1.0, 1.0, u[i] + 0.35 * direction[i]) - u[i];
    const auto next = stepParameters(projection, parameters, du, parameterRanges_);
    for (auto& element : elements_)
        element->setHeading(next);
    space_.setParameters(parameters, parameterRanges_);
    space_.setHeading(du);
    std::vector<HeadingView::Row> rows;
    const auto& t = look_.theme();
    for (size_t k = 0; k < groups_.size() && rows.size() < 12; ++k)
    {
        const auto& group = groups_[k];
        // The group's parameter that moves most, averaged over its instances.
        size_t best = 0;
        double bestSize = -1, bestChange = 0;
        for (size_t q = 0; q < group.members.front().count; ++q)
        {
            double change = 0, size = 0;
            for (const auto& member : group.members)
            {
                const auto d = member.offset + q;
                if (d >= next.size() || d >= parameters.size() || d >= parameterRanges_.size())
                    continue;
                const auto width = parameterRanges_[d][1] - parameterRanges_[d][0];
                if (width <= 0)
                    continue;
                const auto c = (next[d] - parameters[d]) / width;
                change += c;
                size += std::abs(c);
            }
            if (size > bestSize)
            {
                best = q;
                bestSize = size;
                bestChange = change / static_cast<double>(group.members.size());
            }
        }
        rows.push_back({group.title, best < group.names.size() ? group.names[best] : juce::String(),
                        familyColour(t, group.primitive), bestChange});
    }
    heading_.setRows(std::move(rows), source);
}
void Editor::timerCallback()
{
    precision_.setText(processor_.scalarBytes() == 8 ? "Uniform DSP precision: float64"
                                                     : "Uniform DSP precision: float32",
                       juce::dontSendNotification);
    if (processor_.programRevision.load() != revision_)
        refreshSound();
    if (const auto warning = processor_.hostWarningRevision.load(std::memory_order_acquire);
        warning != warningRevision_)
    {
        warningRevision_ = warning;
        const auto text = processor_.hostWarning();
        showStatus(text, true);
        status_.setTooltip(text);
    }
    syncMode();
    undo_.setEnabled(processor_.undoManager().canUndo());
    redo_.setEnabled(processor_.undoManager().canRedo());
    if (hasScope())
    {
        scope_.tick();
        shape_.refresh(view_ == analysisView ? scope_.tilt() : std::nullopt);
    }
    meters_.repaint();
    exploration_.repaint();
    const auto fresh = telemetryFresh();
    if (hasScope())
    {
        std::vector<float> parameters, levels;
        if (view_ == analysisView && fresh)
        {
            const auto count = juce::jmin(processor_.liveParameters.size(),
                                          sound_.at("tensors").at("parameters").at("values").size());
            for (size_t i = 0; i < count; ++i)
                parameters.push_back(processor_.liveParameters[i].load(std::memory_order_relaxed));
            const auto instances = juce::jmin(processor_.instanceLevels.size(),
                                              sound_.value("instances", nlohmann::json::array()).size());
            for (size_t i = 0; i < instances; ++i)
                levels.push_back(processor_.instanceLevels[i].load(std::memory_order_relaxed));
        }
        if (!spaceDragging_)
            space_.setValues(currentLayerValues());
        if (view_ == analysisView)
        {
            const auto rate = processor_.getSampleRate();
            for (auto& element : elements_)
                element->setLive(parameters, levels, rate);
            auto now = sound_.at("tensors").at("parameters").at("values").get<std::vector<double>>();
            for (size_t i = 0; i < parameters.size() && i < now.size(); ++i)
                now[i] = parameters[i];
            updateHeading(now);
        }
        std::vector<std::pair<juce::String, std::vector<double>>> markers;
        if (highLayer_ == 0)
            for (size_t k = 0; k < snapshots_.size(); ++k)
                if (snapshots_[k].valid && selectedSnapshot_ != static_cast<int>(k))
                {
                    auto values = currentLayerValues();
                    for (size_t i = 0; i < values.size() && i < 8; ++i)
                        values[i] = snapshots_[k].controls[i];
                    markers.push_back({k == 0 ? "A" : "B", std::move(values)});
                }
        space_.setMarkers(std::move(markers));
    }
    if (view_ == controlsView && fresh)
        layerState_.setValues(liveLayerValues());
    if (view_ == engineView)
        repaint(engineArea_);
    if (view_ == instancesView)
    {
        primitives_.repaint();
        for (size_t i = 0; i < parameterRows_.size() && i < parameterRowIndex_.size(); ++i)
        {
            const auto index = parameterRowIndex_[i];
            parameterRows_[i]->setLive(
                fresh && index >= 0 && static_cast<size_t>(index) < processor_.liveParameters.size()
                    ? std::optional<double>(processor_.liveParameters[static_cast<size_t>(index)].load(
                          std::memory_order_relaxed))
                    : std::nullopt,
                parameterLiveColour_[i]);
        }
    }
    if (view_ == tensorView && fresh)
    {
        const auto layers = sound_.value("control_layers", nlohmann::json::array());
        const auto layer = static_cast<size_t>(juce::jmax(0, mappingLayer_.getSelectedId() - 1));
        const auto values = liveLayerValues();
        std::vector<float> fractions;
        size_t offset = 0;
        for (size_t l = 0; l < layer && l < layers.size(); ++l)
            offset += layers[l].at("values").size();
        if (layer < layers.size())
            for (size_t i = 0; i < layers[layer].at("values").size() && offset + i < values.size(); ++i)
            {
                const auto& range = layers[layer].at("ranges").at(i);
                const auto low = range.at(0).get<double>(), high = range.at(1).get<double>();
                fractions.push_back(high > low ? static_cast<float>((values[offset + i] - low) / (high - low))
                                               : 0.0f);
            }
        matrix_.setLive(std::move(fractions));
    }
    // The flow line carries notes and timing; this label only appears when updates were rejected.
    if (const auto failures = processor_.failures.load(); failures > 0)
    {
        telemetry_.setColour(juce::Label::textColourId, look_.theme().warn);
        telemetry_.setText(juce::String(static_cast<juce::int64>(failures)) + " rejected",
                           juce::dontSendNotification);
        telemetry_.setTooltip(juce::String(static_cast<juce::int64>(failures)) +
                              " runtime/model updates rejected; DSP retains valid controls");
    }
    repaint(footer_);
}
} // namespace alfa::tensorhost
