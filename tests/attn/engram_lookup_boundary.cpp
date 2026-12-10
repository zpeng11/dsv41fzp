// P0079 public caller boundary: successful supply and retry after a row read fails.
#include "df/attn/engram_lookup.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

void require(bool condition) {
  if (!condition) throw std::runtime_error("Engram lookup boundary failed");
}

void check_rows(const std::array<df::attn::EngramRows, 2>& rows) {
  for (const auto& layer : rows) {
    require(layer.hash_ids.size() == 24 && layer.w_codes.size() == 6144 &&
            layer.scales.size() == 192);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 10 && std::string(argv[1]) == "--suite");
    const std::string suite = argv[2];
    const std::array<df::attn::EngramTableSource, 2> sources{{
        {argv[4], std::stoull(argv[5]), std::stoull(argv[6])},
        {argv[7], std::stoull(argv[8]), std::stoull(argv[9])}}};
    df::attn::EngramLookup lookup(argv[3], sources);
    auto first = lookup.step(3);
    check_rows(first);
    require(lookup.next_position() == 1);
    if (suite == "consumer") {
      check_rows(lookup.step(9));
      require(lookup.next_position() == 2);
    } else if (suite == "contract") {
      const std::vector<std::int64_t> saved_ids(first[0].hash_ids.begin(), first[0].hash_ids.end());
      const std::vector<std::uint8_t> saved_codes(first[0].w_codes.begin(), first[0].w_codes.end());
      bool rejected = false;
      try {
        lookup.step(129280);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected && lookup.next_position() == 1);
      df::attn::EngramLookup clean(argv[3], sources);
      clean.step(3);
      const auto expected = clean.step(9);
      const int fd = ::open(sources[1].path.c_str(), O_RDWR | O_CLOEXEC);
      require(fd >= 0);
      struct stat original {};
      require(::fstat(fd, &original) == 0);
      require(::ftruncate(fd, static_cast<off_t>(sources[1].scales_offset)) == 0);
      rejected = false;
      try {
        lookup.step(9);
      } catch (const std::runtime_error&) {
        rejected = true;
      }
      require(rejected && lookup.next_position() == 1);
      require(std::equal(saved_ids.begin(), saved_ids.end(), first[0].hash_ids.begin()));
      require(std::equal(saved_codes.begin(), saved_codes.end(), first[0].w_codes.begin()));
      require(::ftruncate(fd, original.st_size) == 0);
      for (const auto& rows : {first[1], expected[1]}) {
        for (std::size_t column = 0; column != 24; ++column) {
          require(::pwrite(fd, rows.scales.data() + column * 8, 8,
                           static_cast<off_t>(sources[1].scales_offset +
                                              rows.hash_ids[column] * 8)) == 8);
        }
      }
      ::close(fd);
      const auto retry = lookup.step(9);
      for (std::size_t layer = 0; layer != 2; ++layer) {
        require(std::equal(retry[layer].hash_ids.begin(), retry[layer].hash_ids.end(),
                           expected[layer].hash_ids.begin()));
        require(std::equal(retry[layer].w_codes.begin(), retry[layer].w_codes.end(),
                           expected[layer].w_codes.begin()));
        require(std::equal(retry[layer].scales.begin(), retry[layer].scales.end(),
                           expected[layer].scales.begin()));
      }
      require(lookup.next_position() == 2);
      lookup.reset();
      require(lookup.next_position() == 0);
      const auto reset_first = lookup.step(3);
      const auto reset_second = lookup.step(9);
      for (std::size_t layer = 0; layer != 2; ++layer) {
        require(std::equal(reset_first[layer].hash_ids.begin(),
                           reset_first[layer].hash_ids.end(),
                           first[layer].hash_ids.begin()));
        require(std::equal(reset_first[layer].w_codes.begin(),
                           reset_first[layer].w_codes.end(),
                           first[layer].w_codes.begin()));
        require(std::equal(reset_second[layer].hash_ids.begin(),
                           reset_second[layer].hash_ids.end(),
                           expected[layer].hash_ids.begin()));
        require(std::equal(reset_second[layer].w_codes.begin(),
                           reset_second[layer].w_codes.end(),
                           expected[layer].w_codes.begin()));
      }
      require(lookup.next_position() == 2);
    } else {
      throw std::invalid_argument("unknown boundary suite");
    }
    std::cout << "PASS " << suite << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
