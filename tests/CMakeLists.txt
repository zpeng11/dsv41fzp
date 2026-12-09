# Unified CTest entry (P0009–P0031): build baseline, quant and core suites.
# Sanitizer scopes register only their selected subtree and compile-flag check.

function(df_add_python_test name script)
  add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" "${script}" ${ARGN})
  set_tests_properties(${name} PROPERTIES ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
endfunction()

# P0089: keep the parent golden label on every shard; COST is a scheduling hint.
function(df_golden name cost)
  set_tests_properties(${name} PROPERTIES LABELS golden COST ${cost})
endfunction()

function(df_add_golden_reference name script combination_cost)
  foreach(suite IN LISTS ARGN)
    set(test ${name}.${suite})
    df_add_python_test(${test} "${script}" --suite ${suite})
    set(cost 25)
    if(suite STREQUAL "combination")
      set(cost ${combination_cost})
    elseif(suite STREQUAL "sensitivity")
      math(EXPR cost "${combination_cost} / 2")
    endif()
    df_golden(${test} ${cost})
  endforeach()
endfunction()

set(DF_COMPILE_FLAGS_CHECK "${CMAKE_CURRENT_SOURCE_DIR}/cpu/build_baseline/check_compile_flags.py")

if(NOT DF_TEST_SCOPE STREQUAL "core")
  add_subdirectory(quant)
endif()
if(NOT DF_TEST_SCOPE STREQUAL "quant")
  add_subdirectory(core)
  add_subdirectory(attn)
  add_subdirectory(block)
  add_subdirectory(artifact)
  add_subdirectory(prefill)
endif()
add_subdirectory(platform)
add_subdirectory(kernels)

if(DF_TEST_SCOPE STREQUAL "quant")
  df_add_python_test(quant.compile_flags "${DF_COMPILE_FLAGS_CHECK}"
    --compile-commands "${PROJECT_BINARY_DIR}/compile_commands.json" --profile quant-sanitize)
  return()
elseif(DF_TEST_SCOPE STREQUAL "core")
  df_add_python_test(core.compile_flags "${DF_COMPILE_FLAGS_CHECK}"
    --compile-commands "${PROJECT_BINARY_DIR}/compile_commands.json" --profile core-sanitize)
  return()
endif()

add_subdirectory(cpu/build_baseline)

df_add_python_test(quant.formats "${PROJECT_SOURCE_DIR}/tests/quant/test_formats.py")
df_add_python_test(quant.compute "${PROJECT_SOURCE_DIR}/tests/quant/test_compute.py")
df_add_python_test(quant.fp8_compute "${PROJECT_SOURCE_DIR}/tests/quant/test_fp8_compute.py")
df_add_python_test(quant.fp8_linear "${PROJECT_SOURCE_DIR}/tests/quant/test_fp8_linear.py")
df_add_python_test(quant.act_quant "${PROJECT_SOURCE_DIR}/tests/quant/test_act_quant.py")
df_add_python_test(quant.fp4_act_quant "${PROJECT_SOURCE_DIR}/tests/quant/test_fp4_act_quant.py")
df_add_python_test(quant.expert "${PROJECT_SOURCE_DIR}/tests/quant/test_expert.py")
df_add_python_test(quant.shared_expert "${PROJECT_SOURCE_DIR}/tests/quant/test_shared_expert.py")
df_add_python_test(quant.shared_expert.sensitivity "${PROJECT_SOURCE_DIR}/tests/quant/shared_expert_sensitivity.py")
df_add_python_test(core.router "${PROJECT_SOURCE_DIR}/tests/core/test_router.py")
df_add_python_test(core.moe "${PROJECT_SOURCE_DIR}/tests/core/test_moe.py")
df_add_python_test(core.full_moe "${PROJECT_SOURCE_DIR}/tests/core/test_full_moe.py")
df_add_python_test(core.mhc "${PROJECT_SOURCE_DIR}/tests/core/test_mhc.py")
df_add_python_test(core.mhc.wiring "${PROJECT_SOURCE_DIR}/tests/core/test_mhc_wiring.py")
df_add_python_test(core.ffn "${PROJECT_SOURCE_DIR}/tests/core/test_ffn.py")
df_add_python_test(core.attention_projection "${PROJECT_SOURCE_DIR}/tests/core/test_attention_projection.py")
df_add_python_test(core.bf16_grouped_linear "${PROJECT_SOURCE_DIR}/tests/core/test_bf16_grouped_linear.py")
df_add_python_test(core.attention_output_projection "${PROJECT_SOURCE_DIR}/tests/core/test_attention_output_projection.py")
df_add_python_test(core.rope "${PROJECT_SOURCE_DIR}/tests/core/test_rope.py")
df_add_python_test(attn.sparse_attention.math "${PROJECT_SOURCE_DIR}/tests/attn/test_sparse_attention_math.py")
df_add_python_test(attn.sparse_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_sparse_attention.py")
df_add_python_test(attn.engram "${PROJECT_SOURCE_DIR}/tests/attn/test_engram.py")
df_add_python_test(attn.compressor "${PROJECT_SOURCE_DIR}/tests/attn/test_compressor.py")
df_add_golden_reference(attn.compressed_kv "${PROJECT_SOURCE_DIR}/tests/attn/test_compressed_kv.py"
  65 combination contract environment)
df_add_python_test(attn.full_indexer "${PROJECT_SOURCE_DIR}/tests/attn/test_full_indexer.py")
df_add_python_test(attn.ratio1_index_k "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_index_k.py")
df_add_golden_reference(attn.ratio1_kv "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_kv.py"
  65 combination contract environment)
df_add_golden_reference(attn.ratio1_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_attention.py"
  275 combination contract environment harness)
df_add_golden_reference(attn.ratio1_attention_runtime "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_attention_runtime.py"
  100 combination contract environment)
df_add_golden_reference(attn.ratio1_attention_sublayer "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_attention_sublayer.py"
  130 combination contract sensitivity)
df_add_python_test(attn.candidate_indexer "${PROJECT_SOURCE_DIR}/tests/attn/test_candidate_indexer.py")
df_add_python_test(attn.reindex_indexer "${PROJECT_SOURCE_DIR}/tests/attn/test_reindex_indexer.py")
df_add_golden_reference(attn.reindex_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_reindex_attention.py"
  600 combination contract environment harness)
df_add_golden_reference(attn.reindex_attention_runtime "${PROJECT_SOURCE_DIR}/tests/attn/test_reindex_attention_runtime.py"
  650 combination contract sensitivity)
df_add_golden_reference(attn.ratio1_reuse_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_reuse_attention.py"
  620 combination contract environment)
df_add_golden_reference(attn.ratio1_reuse_attention_runtime "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_reuse_attention_runtime.py"
  245 combination contract sensitivity)
df_add_golden_reference(attn.ratio1_reuse_attention_sublayer "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_reuse_attention_sublayer.py"
  235 combination contract sensitivity)
df_add_golden_reference(attn.compressed_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_compressed_attention.py"
  180 combination contract environment)
df_add_golden_reference(attn.compressed_attention_runtime "${PROJECT_SOURCE_DIR}/tests/attn/test_compressed_attention_runtime.py"
  270 combination contract environment)
df_add_golden_reference(attn.reuse_compressed_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_reuse_compressed_attention.py"
  125 combination contract environment)
df_add_golden_reference(attn.swa_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_swa_attention.py"
  70 combination contract environment)
df_add_python_test(attn.swa_sublayer "${PROJECT_SOURCE_DIR}/tests/attn/test_swa_sublayer.py")
df_add_golden_reference(block.swa_block "${PROJECT_SOURCE_DIR}/tests/block/test_swa_block.py"
  135 combination contract environment)
df_add_golden_reference(block.ratio1_block "${PROJECT_SOURCE_DIR}/tests/block/test_ratio1_block.py"
  95 combination contract environment)
df_add_golden_reference(block.layer1_block "${PROJECT_SOURCE_DIR}/tests/block/test_layer1_block.py"
  85 combination contract environment)
df_add_golden_reference(block.two_layer_forward "${PROJECT_SOURCE_DIR}/tests/block/test_two_layer_forward.py"
  135 combination contract environment)
df_add_python_test(core.router.expert "${PROJECT_SOURCE_DIR}/tests/core/test_router_expert.py"
  --exe $<TARGET_FILE:df_quant_exec>)
df_add_python_test(tools.check_repo "${PROJECT_SOURCE_DIR}/tests/tools/test_check_repo.py")
df_add_python_test(tools.check_compile_flags "${PROJECT_SOURCE_DIR}/tests/tools/test_check_compile_flags.py")
df_add_python_test(tools.ckpt_inventory "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_inventory.py")
df_add_python_test(tools.engram_tables "${PROJECT_SOURCE_DIR}/tests/tools/test_engram_tables.py")
df_add_python_test(tools.text_codec "${PROJECT_SOURCE_DIR}/tests/tools/test_text_codec.py")

df_add_python_test(tools.bench_prompts "${PROJECT_SOURCE_DIR}/tests/tools/test_bench_prompts.py")
df_add_python_test(tools.ref_cache "${PROJECT_SOURCE_DIR}/tests/tools/test_ref_cache.py")
df_add_python_test(serve.unit "${PROJECT_SOURCE_DIR}/serve/test_serve.py")
df_add_python_test(tools.trace_analyze "${PROJECT_SOURCE_DIR}/tests/tools/test_trace_analyze.py")
df_add_python_test(tools.quality_gate "${PROJECT_SOURCE_DIR}/tests/tools/test_quality_gate.py"
  --exe $<TARGET_FILE:df_model_runner_exec>)
df_add_python_test(serve.anthropic "${PROJECT_SOURCE_DIR}/serve/test_anthropic_api.py"
  --exe $<TARGET_FILE:df_model_runner_exec>)
