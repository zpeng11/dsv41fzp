# Unified CTest entry (P0009–P0031): build baseline, quant and core suites.
# Sanitizer scopes register only their selected subtree and compile-flag check.

function(df_add_python_test name script)
  add_test(NAME ${name} COMMAND "${Python3_EXECUTABLE}" "${script}" ${ARGN})
  set_tests_properties(${name} PROPERTIES ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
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
endif()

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
df_add_python_test(attn.compressed_kv "${PROJECT_SOURCE_DIR}/tests/attn/test_compressed_kv.py")
df_add_python_test(attn.full_indexer "${PROJECT_SOURCE_DIR}/tests/attn/test_full_indexer.py")
df_add_python_test(attn.ratio1_index_k "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_index_k.py")
df_add_python_test(attn.ratio1_kv "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_kv.py")
df_add_python_test(attn.ratio1_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_attention.py")
df_add_python_test(attn.ratio1_attention_runtime "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_attention_runtime.py")
df_add_python_test(attn.ratio1_attention_sublayer "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_attention_sublayer.py")
df_add_python_test(attn.candidate_indexer "${PROJECT_SOURCE_DIR}/tests/attn/test_candidate_indexer.py")
df_add_python_test(attn.reindex_indexer "${PROJECT_SOURCE_DIR}/tests/attn/test_reindex_indexer.py")
df_add_python_test(attn.reindex_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_reindex_attention.py")
df_add_python_test(attn.reindex_attention_runtime "${PROJECT_SOURCE_DIR}/tests/attn/test_reindex_attention_runtime.py")
df_add_python_test(attn.ratio1_reuse_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_reuse_attention.py")
df_add_python_test(attn.ratio1_reuse_attention_runtime "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_reuse_attention_runtime.py")
df_add_python_test(attn.ratio1_reuse_attention_sublayer "${PROJECT_SOURCE_DIR}/tests/attn/test_ratio1_reuse_attention_sublayer.py")
df_add_python_test(attn.compressed_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_compressed_attention.py")
df_add_python_test(attn.compressed_attention_runtime "${PROJECT_SOURCE_DIR}/tests/attn/test_compressed_attention_runtime.py")
df_add_python_test(attn.reuse_compressed_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_reuse_compressed_attention.py")
df_add_python_test(attn.swa_attention "${PROJECT_SOURCE_DIR}/tests/attn/test_swa_attention.py")
df_add_python_test(attn.swa_sublayer "${PROJECT_SOURCE_DIR}/tests/attn/test_swa_sublayer.py")
df_add_python_test(block.swa_block "${PROJECT_SOURCE_DIR}/tests/block/test_swa_block.py")
df_add_python_test(block.ratio1_block "${PROJECT_SOURCE_DIR}/tests/block/test_ratio1_block.py")
df_add_python_test(block.layer1_block "${PROJECT_SOURCE_DIR}/tests/block/test_layer1_block.py")
df_add_python_test(block.two_layer_forward "${PROJECT_SOURCE_DIR}/tests/block/test_two_layer_forward.py")
df_add_python_test(core.router.expert "${PROJECT_SOURCE_DIR}/tests/core/test_router_expert.py"
  --exe $<TARGET_FILE:df_quant_exec>)
df_add_python_test(tools.check_repo "${PROJECT_SOURCE_DIR}/tests/tools/test_check_repo.py")
df_add_python_test(tools.check_compile_flags "${PROJECT_SOURCE_DIR}/tests/tools/test_check_compile_flags.py")
df_add_python_test(tools.ckpt_inventory "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_inventory.py")
df_add_python_test(tools.engram_tables "${PROJECT_SOURCE_DIR}/tests/tools/test_engram_tables.py")
df_add_python_test(tools.text_codec "${PROJECT_SOURCE_DIR}/tests/tools/test_text_codec.py")

# D0061: tests measured over 60 s at 0.1.73; fast presets exclude this label.
# Only tests registered in this directory; subtree tests label themselves.
set(DF_GOLDEN_TESTS
  attn.reindex_attention_runtime
  attn.reindex_attention
  attn.ratio1_reuse_attention
  attn.compressed_attention_runtime
  attn.ratio1_attention
  attn.ratio1_reuse_attention_runtime
  attn.ratio1_reuse_attention_sublayer
  attn.compressed_attention
  attn.ratio1_attention_sublayer
  attn.reuse_compressed_attention
  attn.ratio1_attention_runtime
  attn.compressed_kv
  attn.ratio1_kv
  attn.swa_attention
  block.two_layer_forward
  block.ratio1_block
  block.layer1_block
  block.swa_block
)
set_tests_properties(${DF_GOLDEN_TESTS} PROPERTIES LABELS golden)

df_add_python_test(serve.unit "${PROJECT_SOURCE_DIR}/serve/test_serve.py")
