cmake_minimum_required(VERSION 3.21)
project(stem_signal VERSION 1.0.0 LANGUAGES CXX)

option(STEM_SIGNAL_WITH_HIGHWAY "Enable Google Highway SIMD acceleration in stem_signal" ON)
option(STEM_SIGNAL_NO_EXCEPTIONS_RTTI "Compile stem_signal without C++ exceptions and RTTI" OFF)
option(STEM_SIGNAL_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in stem_signal" ${PROJECT_IS_TOP_LEVEL})
option(STEM_SIGNAL_BUILD_TESTS "Build stem_signal unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(STEM_SIGNAL_BUILD_TESTS)
    enable_testing()
endif()

if(STEM_SIGNAL_WITH_HIGHWAY AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_HIGHWAY)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/build/_deps/highway-src/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../numkit/bundle/build/_deps/highway-src/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../../numkit/bundle/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
    endif()
endif()

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel" CACHE PATH "Local keel checkout")
    endif()
    if(STEM_SIGNAL_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        2714eebb64c58fbcd5ca1da3249ca150557042a1
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET keel::fft)
    find_package(keel_fft QUIET CONFIG)
    if(TARGET keel::keel_fft AND NOT TARGET keel::fft)
        add_library(keel::fft ALIAS keel::keel_fft)
    endif()
endif()
if(NOT TARGET keel::fft)
    include(FetchContent)
    set(KEEL_FFT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_FFT)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_FFT "${CMAKE_CURRENT_SOURCE_DIR}/../fft" CACHE PATH "Local keel_fft checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_FFT)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_FFT "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft" CACHE PATH "Local keel_fft checkout")
    endif()
    if(STEM_SIGNAL_NO_EXCEPTIONS_RTTI)
        set(KEEL_FFT_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel_fft
        GIT_REPOSITORY https://github.com/keelcpp/fft.git
        GIT_TAG        e35e34a6ea2f180c872f61ea5ae856d0efdbe84a
    )
    FetchContent_MakeAvailable(keel_fft)
endif()

if(NOT TARGET stem::poly)
    find_package(stem_poly QUIET CONFIG)
    if(TARGET stem::stem_poly AND NOT TARGET stem::poly)
        add_library(stem::poly ALIAS stem::stem_poly)
    endif()
endif()
if(NOT TARGET stem::poly)
    include(FetchContent)
    set(STEM_POLY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../poly/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_POLY)
        set(FETCHCONTENT_SOURCE_DIR_STEM_POLY "${CMAKE_CURRENT_SOURCE_DIR}/../poly" CACHE PATH "Local stem_poly checkout")
    endif()
    if(STEM_SIGNAL_NO_EXCEPTIONS_RTTI)
        set(STEM_POLY_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        stem_poly
        GIT_REPOSITORY https://github.com/stemcpp/poly.git
        GIT_TAG        baa9dd7b12b59503730b9d66ec938ab20d4c91c1
    )
    FetchContent_MakeAvailable(stem_poly)
endif()

if(NOT TARGET stem::interp)
    find_package(stem_interp QUIET CONFIG)
    if(TARGET stem::stem_interp AND NOT TARGET stem::interp)
        add_library(stem::interp ALIAS stem::stem_interp)
    endif()
endif()
if(NOT TARGET stem::interp)
    include(FetchContent)
    set(STEM_INTERP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../interp/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_INTERP)
        set(FETCHCONTENT_SOURCE_DIR_STEM_INTERP "${CMAKE_CURRENT_SOURCE_DIR}/../interp" CACHE PATH "Local stem_interp checkout")
    endif()
    if(STEM_SIGNAL_NO_EXCEPTIONS_RTTI)
        set(STEM_INTERP_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        stem_interp
        GIT_REPOSITORY https://github.com/stemcpp/interp.git
        GIT_TAG        0eab5281e4a1bfde6cff5af32fbc8437a77a2e9c
    )
    FetchContent_MakeAvailable(stem_interp)
endif()

if(STEM_SIGNAL_WITH_HIGHWAY)
    if(NOT TARGET hwy)
        find_package(hwy QUIET CONFIG)
        if(TARGET hwy::hwy AND NOT TARGET hwy)
            add_library(hwy ALIAS hwy::hwy)
        endif()
    endif()
    if(NOT TARGET hwy)
        include(FetchContent)
        if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_HIGHWAY)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../numkit/bundle/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../../numkit/bundle/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            endif()
        endif()
        set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
        set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
        set(_stem_signal_saved_warn_deprecated "${CMAKE_WARN_DEPRECATED}")
        set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            highway
            GIT_REPOSITORY https://github.com/google/highway.git
            GIT_TAG        1.2.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(highway)
        if(DEFINED _stem_signal_saved_warn_deprecated AND NOT "${_stem_signal_saved_warn_deprecated}" STREQUAL "")
            set(CMAKE_WARN_DEPRECATED "${_stem_signal_saved_warn_deprecated}" CACHE BOOL "" FORCE)
        endif()
    endif()
endif()

set(STEM_SIGNAL_SOURCES
    src/windows.cpp
    src/conv.cpp
    src/filter.cpp
    src/biquad_eq.cpp
    src/transforms.cpp
    src/dct.cpp
    src/fwht.cpp
    src/hilbert.cpp
    src/smoothing.cpp
    src/findpeaks.cpp
    src/spectral.cpp
    src/iir_design.cpp
    src/multirate.cpp
    src/fir_design.cpp
    src/conversions.cpp
    src/modeling.cpp
    src/spectral_metrics.cpp
    src/waveforms.cpp
    src/pulse_roi.cpp
    src/streaming.cpp
    src/signal_batch.cpp
    src/dsp_objects.cpp
)

if(STEM_SIGNAL_WITH_HIGHWAY)
    list(APPEND STEM_SIGNAL_SOURCES
        src/fir_highway.cpp
        src/sos_highway.cpp
        src/osc_waveshape_highway.cpp
    )
else()
    list(APPEND STEM_SIGNAL_SOURCES
        src/signal_portable.cpp
    )
endif()

add_library(stem_signal STATIC ${STEM_SIGNAL_SOURCES})
add_library(stem::signal ALIAS stem_signal)

target_link_libraries(stem_signal
    PUBLIC  keel::keel
    PRIVATE keel::fft stem::poly stem::interp
)
if(STEM_SIGNAL_WITH_HIGHWAY)
    target_link_libraries(stem_signal PRIVATE hwy)
    target_compile_definitions(stem_signal PRIVATE STEM_SIGNAL_WITH_HIGHWAY=1)
    get_target_property(_stem_signal_hwy_inc hwy INTERFACE_INCLUDE_DIRECTORIES)
    if(_stem_signal_hwy_inc)
        target_include_directories(stem_signal SYSTEM PRIVATE ${_stem_signal_hwy_inc})
    endif()
endif()

target_compile_features(stem_signal PUBLIC cxx_std_20)
set_target_properties(stem_signal PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(stem_signal
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(MSVC)
    target_compile_options(stem_signal PRIVATE /bigobj)
    if(STEM_SIGNAL_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(stem_signal PUBLIC /EHs-c- /GR-)
        target_compile_definitions(stem_signal PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(STEM_SIGNAL_NO_EXCEPTIONS_RTTI)
        target_compile_options(stem_signal PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

keel_enforce_guidelines(stem_signal
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    ALLOWED_ANGLE_PREFIXES "keel/" "stem/" "hwy/"
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    STANDALONE_HEADERS ${STEM_SIGNAL_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${STEM_SIGNAL_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS stem_signal EXPORT stem_signalTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/stem DESTINATION include)
install(EXPORT stem_signalTargets
    FILE stem_signalTargets.cmake
    NAMESPACE stem::
    DESTINATION lib/cmake/stem_signal
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/stem_signalConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_signalConfig.cmake"
    INSTALL_DESTINATION lib/cmake/stem_signal
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/stem_signalConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/stem_signalConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_signalConfigVersion.cmake"
    DESTINATION lib/cmake/stem_signal
)

if(STEM_SIGNAL_BUILD_TESTS)
    enable_testing()

    add_executable(test_signal tests/test_signal.cpp)
    target_link_libraries(test_signal PRIVATE stem::signal)
    keel_enforce_guidelines(test_signal
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        ALLOWED_ANGLE_PREFIXES "keel/" "stem/"
        WARNINGS ON
        WARNINGS_AS_ERRORS ${STEM_SIGNAL_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_signal COMMAND test_signal)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()
