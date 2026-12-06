# Pinned third-party dependencies, fetched with CPM.
# Set CPM_SOURCE_CACHE (env or cache var) to share downloads between build trees:
#   export CPM_SOURCE_CACHE=$HOME/.cache/CPM

include(CPM)

# JSON for tensor programs, presets and the native C API.
CPMAddPackage(
    NAME nlohmann_json
    GITHUB_REPOSITORY nlohmann/json
    VERSION 3.11.3
    SYSTEM TRUE)

if(ALFA_BUILD_TESTS)
    CPMAddPackage(
        NAME Catch2
        GITHUB_REPOSITORY catchorg/Catch2
        VERSION 3.9.1
        GIT_SHALLOW TRUE
        SYSTEM TRUE)
    list(APPEND CMAKE_MODULE_PATH "${Catch2_SOURCE_DIR}/extras")
endif()

if(ALFA_BUILD_PLUGIN)
    # JUCE is used under AGPLv3 until the licence decision is made (see README).
    CPMAddPackage(
        NAME JUCE
        GITHUB_REPOSITORY juce-framework/JUCE
        GIT_TAG 8.0.9
        GIT_SHALLOW TRUE
        SYSTEM TRUE)
endif()
