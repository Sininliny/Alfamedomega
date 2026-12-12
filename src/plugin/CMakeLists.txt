# The product target for every format. The processor, editor and tests live in src/tensor_plugin.

set(ALFA_FORMATS VST3 Standalone)
if(APPLE)
    list(APPEND ALFA_FORMATS AU)
endif()
if(ALFA_AAX_SDK_PATH)
    juce_set_aax_sdk_path("${ALFA_AAX_SDK_PATH}")
    list(APPEND ALFA_FORMATS AAX)
endif()

# Identity codes are PROVISIONAL. They must be fixed before the first public build,
# because changing them breaks saved sessions and presets (packaging plan, section 2).
juce_add_plugin(Alfamedomega
    PRODUCT_NAME "Alfamedomega" COMPANY_NAME "Alfamedomega"
    BUNDLE_ID "com.alfamedomega.tensor" PLUGIN_MANUFACTURER_CODE Alfm PLUGIN_CODE Aftn
    FORMATS ${ALFA_FORMATS} IS_SYNTH FALSE NEEDS_MIDI_INPUT TRUE NEEDS_MIDI_OUTPUT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE COPY_PLUGIN_AFTER_BUILD FALSE
    VST3_CATEGORIES Fx Instrument
    AU_MAIN_TYPE kAudioUnitType_MusicEffect)
target_link_libraries(Alfamedomega PRIVATE Alfa::tensorHost
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
if(MSVC)
    target_compile_options(Alfamedomega PRIVATE /utf-8)
endif()
target_sources(Alfamedomega_Standalone PRIVATE ${PROJECT_SOURCE_DIR}/src/tensor_plugin/src/StandaloneMain.cpp)
target_compile_definitions(Alfamedomega_Standalone PRIVATE JUCE_USE_CUSTOM_PLUGIN_STANDALONE_APP=1)
