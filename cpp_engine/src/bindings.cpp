// cpp_engine/src/bindings.cpp
#include <pybind11/pybind11.h>
#include "monte_carlo.hpp"

namespace py = pybind11;
using namespace qfengine;

PYBIND11_MODULE(qf_cpp_engine, m) {
    m.doc() = "C++20 Monte Carlo pricing core (OpenMP standard MC + Sobol/Brownian-bridge QMC), "
              "accelerating pricing_engine.models.local_vol_mc's pure-Python path simulator. "
              "See cpp_engine/README.md for build instructions and the accuracy/speed benchmark.";

    py::enum_<OptionType>(m, "OptionType")
        .value("Call", OptionType::Call)
        .value("Put", OptionType::Put);

    py::class_<MCResult>(m, "MCResult")
        .def_readonly("price", &MCResult::price)
        .def_readonly("std_error", &MCResult::std_error)
        .def_readonly("elapsed_seconds", &MCResult::elapsed_seconds)
        .def("__repr__", [](const MCResult& r) {
            return "<MCResult price=" + std::to_string(r.price) +
                   " std_error=" + std::to_string(r.std_error) +
                   " elapsed=" + std::to_string(r.elapsed_seconds) + "s>";
        });

    m.def("price_european_mc", &price_european_mc,
          py::arg("spot"), py::arg("strike"), py::arg("r"), py::arg("q"), py::arg("T"), py::arg("sigma"),
          py::arg("option_type"), py::arg("n_paths"), py::arg("n_steps"),
          py::arg("antithetic") = true, py::arg("seed") = 42,
          "OpenMP-parallel standard Monte Carlo (GBM, Euler path).");

    m.def("price_european_qmc", &price_european_qmc,
          py::arg("spot"), py::arg("strike"), py::arg("r"), py::arg("q"), py::arg("T"), py::arg("sigma"),
          py::arg("option_type"), py::arg("n_paths"), py::arg("n_steps"),
          "Quasi-Monte Carlo: Sobol sequence + Brownian-bridge path construction.");
}
