# Build transcribe.cpp 0.6.0 without the Kestrel port (arch/parakeet/longform.{cpp,h}).
# Loaded by scripts/package_transcribe.sh through CMAKE_PROJECT_transcribe_INCLUDE.
#
# model.cpp is the only other file that includes longform.h, and a quoted include
# finds the sibling header first, so it cannot be shadowed. Instead, compile a copy
# of model.cpp, made in the build directory, with its segmentation code replaced by
# an error. The crate source is only read. Any mismatch with 0.6.0 stops the build.

if(CMAKE_VERSION VERSION_LESS 3.19)
    message(FATAL_ERROR "omit_kestrel: CMake 3.19 or newer is required")
endif()

# Byte offset of `marker` in `text`, which must contain it exactly once.
function(_omit_kestrel_find text marker out)
    string(FIND "${text}" "${marker}" first)
    string(FIND "${text}" "${marker}" last REVERSE)
    if(first EQUAL -1 OR NOT first EQUAL last)
        message(FATAL_ERROR "omit_kestrel: expected exactly one match in model.cpp for: ${marker}")
    endif()
    set(${out} ${first} PARENT_SCOPE)
endfunction()

function(_omit_kestrel)
    get_target_property(source_dir transcribe SOURCE_DIR)
    get_target_property(sources transcribe SOURCES)
    foreach(name model.cpp longform.cpp)
        if(NOT "arch/parakeet/${name}" IN_LIST sources)
            message(FATAL_ERROR "omit_kestrel: arch/parakeet/${name} is not a transcribe source")
        endif()
    endforeach()

    set(parakeet_dir "${source_dir}/arch/parakeet")
    file(READ "${parakeet_dir}/model.cpp" text)

    # Drop everything from the segmentation helpers through needs_longform().
    set(begin_marker "// ----- Long-form: VAD-head pause segmentation, per-segment decode -----")
    set(end_marker "    return pm->hparams.has_vad_head && !longform::fits_one_segment(n_samples, longform_params(pm->hparams));\n}\n")
    _omit_kestrel_find("${text}" "${begin_marker}" begin)
    _omit_kestrel_find("${text}" "${end_marker}" end)
    if(NOT begin LESS end)
        message(FATAL_ERROR "omit_kestrel: model.cpp markers are out of order")
    endif()
    string(LENGTH "${end_marker}" end_length)
    math(EXPR end "${end} + ${end_length}")
    string(SUBSTRING "${text}" 0 ${begin} head)
    string(SUBSTRING "${text}" ${end} -1 tail)

    # Only checkpoints with a VAD head reach this. The callers are unchanged.
    set(replacement [==[
transcribe_status run_longform(ParakeetSession *, ParakeetModel *, const float *, int, const transcribe_run_params *) {
    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "parakeet: long-form segmentation is omitted from this build");
    return TRANSCRIBE_ERR_INPUT_TOO_LONG;
}

bool needs_longform(const ParakeetModel * pm, int n_samples) {
    const ParakeetHParams & hp = pm->hparams;
    return hp.has_vad_head && !(static_cast<double>(n_samples) <=
                                static_cast<double>(hp.seg_max_segment_seconds) * hp.fe_sample_rate);
}
]==])
    set(text "${head}${replacement}${tail}")

    # Do not advertise a feature this build rejects.
    set(feature "transcribe::set_feature(m.get(), TRANSCRIBE_FEATURE_LONG_FORM, true)")
    _omit_kestrel_find("${text}" "${feature}" unused)
    string(REPLACE "${feature}" "transcribe::set_feature(m.get(), TRANSCRIBE_FEATURE_LONG_FORM, false)" text "${text}")

    set(include_line "#include \"longform.h\"\n")
    _omit_kestrel_find("${text}" "${include_line}" unused)
    string(REPLACE "${include_line}" "" text "${text}")

    foreach(leftover "\"longform.h\"" "longform::")
        string(FIND "${text}" "${leftover}" found)
        if(NOT found EQUAL -1)
            message(FATAL_ERROR "omit_kestrel: model.cpp still refers to ${leftover}")
        endif()
    endforeach()

    set(generated "${CMAKE_BINARY_DIR}/omit_kestrel/parakeet_model.cpp")
    file(WRITE "${generated}" "${text}")
    # The copy still needs its former sibling headers.
    set_source_files_properties("${generated}" TARGET_DIRECTORY transcribe
        PROPERTIES INCLUDE_DIRECTORIES "${parakeet_dir}")
    list(REMOVE_ITEM sources arch/parakeet/model.cpp arch/parakeet/longform.cpp)
    list(APPEND sources "${generated}")
    set_property(TARGET transcribe PROPERTY SOURCES ${sources})
    message(STATUS "omit_kestrel: building without arch/parakeet/longform.cpp")
endfunction()

# The transcribe target does not exist yet; run once the top-level file is done.
cmake_language(DEFER CALL _omit_kestrel)
