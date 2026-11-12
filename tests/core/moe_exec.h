// P0026 routed-branch executor support, included inside core_exec's anonymous namespace.

struct MoeMatrixStorage {
  std::size_t n = 0;
  std::size_t k = 0;
  std::vector<std::uint8_t> packed;
  std::vector<std::uint8_t> scales;

  df::quant::ExpertMatrix view() const { return {n, k, packed, scales}; }
};

struct MoeExpertStorage {
  std::array<MoeMatrixStorage, 3> matrices;

  core::RoutedExpert view() const {
    return {matrices[0].view(), matrices[1].view(), matrices[2].view()};
  }
};

std::string run_moe_accumulate(const Request& request) {
  if (!request.has_k || !request.has_trace || request.sections.size() != 2 || request.has_n ||
      request.has_image || request.has_vl || request.has_precision)
    die("moe_accumulate requires only k,trace and two sections");
  if (request.sections[0].size() != request.k || request.sections[1].size() != request.k)
    die("moe_accumulate sections must both have k elements");
  std::vector<std::uint32_t> accumulator(request.k);
  std::vector<std::uint16_t> expert_output(request.k);
  std::vector<std::uint32_t> partial(request.trace ? request.k : 0);
  for (std::size_t i = 0; i < request.k; ++i) {
    accumulator[i] = narrow<std::uint32_t>(request.sections[0][i]);
    expert_output[i] = narrow<std::uint16_t>(request.sections[1][i]);
  }
  const Outcome outcome = guarded([&] {
    core::detail::accumulate_expert_output(expert_output, accumulator, partial);
  });
  if (outcome.kind != Outcome::ok) return error_response(outcome);
  std::string response = "ok ; partial=";
  for (const auto value : partial) append_hex(response, value);
  segment(response, "out", accumulator);
  return response;
}

std::string run_moe(const Request& request) {
  if (!request.has_n || !request.has_k || !request.has_image || !request.has_vl ||
      !request.has_trace || request.has_precision) {
    die("moe requires n,k,image,vl,trace");
  }
  if (request.n > (std::numeric_limits<std::size_t>::max() - 4) / 9)
    die("moe section count overflows size_t");
  const std::size_t expected_sections = 4 + request.n * 9;
  if (request.sections.size() != expected_sections)
    die("moe needs four common sections plus nine sections per expert");
  if (!request.vl && !request.sections[3].empty()) die("vl=0 requires empty fourth section");

  std::vector<std::uint16_t> input(request.sections[0].size());
  std::vector<std::uint16_t> gate(request.sections[1].size());
  std::vector<std::uint32_t> bias(request.sections[2].size());
  std::vector<std::uint32_t> vision(request.sections[3].size());
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = narrow<std::uint16_t>(request.sections[0][i]);
  for (std::size_t i = 0; i < gate.size(); ++i)
    gate[i] = narrow<std::uint16_t>(request.sections[1][i]);
  for (std::size_t i = 0; i < bias.size(); ++i)
    bias[i] = narrow<std::uint32_t>(request.sections[2][i]);
  for (std::size_t i = 0; i < vision.size(); ++i)
    vision[i] = narrow<std::uint32_t>(request.sections[3][i]);

  std::vector<MoeExpertStorage> expert_storage(request.n);
  std::size_t section = 4;
  for (auto& expert : expert_storage) {
    for (auto& matrix : expert.matrices) {
      const auto& dimensions = request.sections[section++];
      if (dimensions.size() != 2) die("each moe matrix descriptor needs n and k");
      matrix.n = narrow<std::size_t>(dimensions[0]);
      matrix.k = narrow<std::size_t>(dimensions[1]);
      matrix.packed.resize(request.sections[section].size());
      for (std::size_t i = 0; i < matrix.packed.size(); ++i)
        matrix.packed[i] = narrow<std::uint8_t>(request.sections[section][i]);
      ++section;
      matrix.scales.resize(request.sections[section].size());
      for (std::size_t i = 0; i < matrix.scales.size(); ++i)
        matrix.scales[i] = narrow<std::uint8_t>(request.sections[section][i]);
      ++section;
    }
  }
  std::vector<core::RoutedExpert> experts;
  experts.reserve(expert_storage.size());
  for (const auto& expert : expert_storage) experts.push_back(expert.view());

  const std::size_t d = request.k;
  const std::size_t h = expert_storage.empty() ? 0 : expert_storage.front().matrices[0].n;
  std::array<std::vector<std::uint32_t>, 5> router_buffers;
  for (auto& buffer : router_buffers) buffer.assign(request.n, 0);
  std::vector<std::uint8_t> input_codes(d);
  std::vector<std::uint8_t> input_scales(d / 32);
  std::vector<std::uint16_t> expert_gate(h);
  std::vector<std::uint16_t> expert_up(h);
  std::vector<std::uint16_t> hidden(h);
  std::vector<std::uint8_t> hidden_codes(h);
  std::vector<std::uint8_t> hidden_scales(h / 32);
  std::vector<std::uint16_t> expert_output(d);
  std::vector<std::uint32_t> accumulator(d);
  std::vector<std::uint32_t> out(d);
  std::vector<std::uint32_t> partial(request.trace ? core::kRouterTopK * d : 0);

  const core::GateMatrix matrix{request.n, request.k, gate};
  const core::RouterWorkspace router_work{router_buffers[0], router_buffers[1], router_buffers[2],
                                          router_buffers[3], router_buffers[4]};
  const df::quant::ExpertWorkspace expert_work{input_codes, input_scales, expert_gate, expert_up,
                                               hidden, hidden_codes, hidden_scales};
  const core::RoutedWorkspace work{router_work, expert_work, expert_output, accumulator};
  std::optional<std::span<const std::uint32_t>> bias_vl;
  if (request.vl) bias_vl = std::span<const std::uint32_t>(vision);
  core::detail::RoutedTrace trace{};
  trace.partial_sums_bits = partial;

  const Outcome outcome = guarded([&] {
    if (request.trace) {
      core::detail::trace_routed(input, matrix, bias, experts, work, out, trace, request.image,
                                 bias_vl);
    } else {
      core::routed(input, matrix, bias, experts, work, out, request.image, bias_vl);
    }
  });
  if (outcome.kind != Outcome::ok) return error_response(outcome);

  std::string response = "ok ; indices=";
  if (request.trace) for (const auto index : trace.route.indices) append_hex64(response, index);
  response += " ; weights=";
  if (request.trace) for (const auto value : trace.route.weights_bits) append_hex(response, value);
  response += " ; experts=";
  if (request.trace) for (const auto index : trace.expert_indices) append_hex64(response, index);
  segment(response, "partial", partial);
  segment(response, "out", out);
  response += " ; expert_output=";
  for (const auto value : expert_output) {
    char buffer[5];
    std::snprintf(buffer, sizeof buffer, "%04x", static_cast<unsigned>(value));
    response += response.back() == '=' ? "" : " ";
    response += buffer;
  }
  return response;
}
