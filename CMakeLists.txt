cmake_minimum_required(VERSION 3.14)
project(ANNchor LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(TBB REQUIRED)
find_package(OpenMP)
add_library(annchor INTERFACE)
target_include_directories(annchor INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(annchor INTERFACE TBB::tbb)
if(OpenMP_CXX_FOUND)
  target_link_libraries(annchor INTERFACE OpenMP::OpenMP_CXX)
endif()
option(ANNCHOR_BUILD_TESTS "Build ANNchor regression tests" OFF)
if(ANNCHOR_BUILD_TESTS)
  enable_testing()

  add_executable(annchor_m1_undo_log_test tests/m1_undo_log_test.cpp)
  target_link_libraries(annchor_m1_undo_log_test PRIVATE annchor)
  add_test(NAME annchor_m1_undo_log_test COMMAND annchor_m1_undo_log_test)
  set_tests_properties(annchor_m1_undo_log_test PROPERTIES
    PASS_REGULAR_EXPRESSION "m1 undo log test ok"
    TIMEOUT 30)

  add_executable(annchor_m1_out_of_order_test
    tests/m1_out_of_order_test.cpp)
  target_link_libraries(annchor_m1_out_of_order_test PRIVATE annchor)
  add_test(NAME annchor_m1_out_of_order_test
    COMMAND annchor_m1_out_of_order_test)
  set_tests_properties(annchor_m1_out_of_order_test PROPERTIES
    PASS_REGULAR_EXPRESSION "m1 out-of-order replay test ok"
    TIMEOUT 30)

  add_executable(annchor_m2_provisional_test tests/m2_provisional_test.cpp)
  target_link_libraries(annchor_m2_provisional_test PRIVATE annchor)
  target_compile_definitions(annchor_m2_provisional_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m2_provisional_test COMMAND annchor_m2_provisional_test)
  set_tests_properties(annchor_m2_provisional_test PROPERTIES
    TIMEOUT 30)

  add_executable(annchor_m2_exact_merge_test tests/m2_exact_merge_test.cpp)
  target_link_libraries(annchor_m2_exact_merge_test PRIVATE annchor)
  target_compile_definitions(annchor_m2_exact_merge_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m2_exact_merge_test COMMAND annchor_m2_exact_merge_test)
  set_tests_properties(annchor_m2_exact_merge_test PROPERTIES
    TIMEOUT 30)

  add_executable(annchor_m2_snapshot_parallel_test tests/m2_snapshot_parallel_test.cpp)
  target_link_libraries(annchor_m2_snapshot_parallel_test PRIVATE annchor)
  target_compile_definitions(annchor_m2_snapshot_parallel_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m2_snapshot_parallel_test COMMAND annchor_m2_snapshot_parallel_test)
  set_tests_properties(annchor_m2_snapshot_parallel_test PROPERTIES
    TIMEOUT 60)

  add_executable(annchor_m2_region_partition_test tests/m2_region_partition_test.cpp)
  target_link_libraries(annchor_m2_region_partition_test PRIVATE annchor)
  target_compile_definitions(annchor_m2_region_partition_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m2_region_partition_test COMMAND annchor_m2_region_partition_test)
  set_tests_properties(annchor_m2_region_partition_test PROPERTIES
    TIMEOUT 60)

  add_executable(annchor_m1_gc_pin_test tests/m1_gc_pin_test.cpp)
  target_link_libraries(annchor_m1_gc_pin_test PRIVATE annchor)
  target_compile_definitions(annchor_m1_gc_pin_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m1_gc_pin_test COMMAND annchor_m1_gc_pin_test)
  set_tests_properties(annchor_m1_gc_pin_test PROPERTIES
    TIMEOUT 30)

  add_executable(annchor_m1_pin_table_test tests/m1_pin_table_test.cpp)
  target_link_libraries(annchor_m1_pin_table_test PRIVATE annchor)
  add_test(NAME annchor_m1_pin_table_test COMMAND annchor_m1_pin_table_test)
  set_tests_properties(annchor_m1_pin_table_test PROPERTIES
    TIMEOUT 60)

  add_executable(annchor_m1_undo_reclaim_test tests/m1_undo_reclaim_test.cpp)
  target_link_libraries(annchor_m1_undo_reclaim_test PRIVATE annchor)
  target_compile_definitions(annchor_m1_undo_reclaim_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m1_undo_reclaim_test COMMAND annchor_m1_undo_reclaim_test)
  set_tests_properties(annchor_m1_undo_reclaim_test PROPERTIES
    TIMEOUT 120)

  add_executable(annchor_m1_committed_traversal_off_test
    tests/m1_committed_traversal_off_test.cpp)
  target_link_libraries(annchor_m1_committed_traversal_off_test PRIVATE annchor)
  target_compile_definitions(annchor_m1_committed_traversal_off_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m1_committed_traversal_off_test
    COMMAND annchor_m1_committed_traversal_off_test)
  set_tests_properties(annchor_m1_committed_traversal_off_test PROPERTIES
    PASS_REGULAR_EXPRESSION "m1 committed traversal off test ok"
    TIMEOUT 120)

  add_executable(annchor_m1_replay_stats_test tests/m1_replay_stats_test.cpp)
  target_link_libraries(annchor_m1_replay_stats_test PRIVATE annchor)
  target_compile_definitions(annchor_m1_replay_stats_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m1_replay_stats_test COMMAND annchor_m1_replay_stats_test)
  set_tests_properties(annchor_m1_replay_stats_test PROPERTIES TIMEOUT 120)

  add_executable(annchor_m1_commit_metadata_growth_test tests/m1_commit_metadata_growth_test.cpp)
  target_link_libraries(annchor_m1_commit_metadata_growth_test PRIVATE annchor)
  target_compile_definitions(annchor_m1_commit_metadata_growth_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m1_commit_metadata_growth_test COMMAND annchor_m1_commit_metadata_growth_test)
  set_tests_properties(annchor_m1_commit_metadata_growth_test PROPERTIES TIMEOUT 300)

  add_executable(annchor_hnsw_entry_point_test tests/hnsw_entry_point_test.cpp)
  target_link_libraries(annchor_hnsw_entry_point_test PRIVATE annchor)
  target_compile_definitions(annchor_hnsw_entry_point_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_hnsw_entry_point_test COMMAND annchor_hnsw_entry_point_test)
  set_tests_properties(annchor_hnsw_entry_point_test PROPERTIES TIMEOUT 300)

  add_executable(annchor_m1_longstream_diag_test tests/m1_longstream_diag_test.cpp)
  target_link_libraries(annchor_m1_longstream_diag_test PRIVATE annchor)
  target_compile_definitions(annchor_m1_longstream_diag_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m1_longstream_diag_test COMMAND annchor_m1_longstream_diag_test)
  set_tests_properties(annchor_m1_longstream_diag_test PROPERTIES TIMEOUT 120)

  add_executable(annchor_m2_kernel_batch_test tests/m2_kernel_batch4_test.cpp)
  target_link_libraries(annchor_m2_kernel_batch_test PRIVATE annchor)
  target_include_directories(annchor_m2_kernel_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ANNchor)
  # Bit identity is checked under the bench flags; UBSan instrumentation lets -Ofast
  # reassociate the two kernels' horizontal sums differently, so keep it off here.
  target_compile_options(annchor_m2_kernel_batch_test PRIVATE -O3 -march=native -Ofast
    -fno-sanitize=undefined)
  add_test(NAME annchor_m2_kernel_batch_test COMMAND annchor_m2_kernel_batch_test)
  set_tests_properties(annchor_m2_kernel_batch_test PROPERTIES
    TIMEOUT 120)

  add_executable(annchor_m3_overlap_test tests/m3_overlap_test.cpp)
  target_link_libraries(annchor_m3_overlap_test PRIVATE annchor)
  add_test(NAME annchor_m3_overlap_test COMMAND annchor_m3_overlap_test)
  set_tests_properties(annchor_m3_overlap_test PROPERTIES
    PASS_REGULAR_EXPRESSION "m3 overlap test ok"
    TIMEOUT 30)

  add_executable(annchor_m3_coop_served_wm_test tests/m3_coop_served_wm_test.cpp)
  target_link_libraries(annchor_m3_coop_served_wm_test PRIVATE annchor)
  target_compile_definitions(annchor_m3_coop_served_wm_test PRIVATE ANNCHOR_ENABLE_TEST_HOOKS)
  add_test(NAME annchor_m3_coop_served_wm_test COMMAND annchor_m3_coop_served_wm_test)
  set_tests_properties(annchor_m3_coop_served_wm_test PROPERTIES TIMEOUT 60)
endif()
