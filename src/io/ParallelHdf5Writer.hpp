// io/hdf5_writer.hpp — collective HDF5 field output + XDMF descriptor.
//
// All ranks open one .h5 per output step via MPI-IO and write a hyperslab of
// every cell-centred field.  Rank 0 additionally emits a .xdmf referencing
// the datasets (3DCORECTMesh, ORIGIN_DXDYDZ), loadable by ParaView.
// Datasets are stored C-order {nz, ny, nx} (x fastest), matching the
// solver's row-major cell indexing.
#pragma once

#include <mpi.h>
#include <array>
#include <cstddef>
#include <string>
#include <vector>
#include "numerics/PrecisionTypes.hpp"

namespace dsmc {

/// One named field on the local block; `data` is host memory, length
/// nx*ny*nz with x fastest (row-major), matching solver layout.
struct MacroscopicFieldView {
    std::string   name;
    const Real*   data;
};

struct SizeDistributionOutput {
    std::string name;
    double x, dx;
    int samples;
    std::vector<double> size_edges, radial_edges, volume, f;
};

struct GlobalDiagnostics {
    double max_rpdim;
    Count n_rpdim_clip;
    std::vector<SizeDistributionOutput> csd;
};

/// Write one output step:
///   file_prefix_000123.h5   — datasets "number_density", "velocity", ...
///   file_prefix_000123.xdmf — XDMF descriptor (rank 0 only)
///
/// global_dims : {nx, ny, nz} cells of the whole domain
/// offset      : {i0, j0, k0} of this rank's block
/// local_dims  : {nx, ny, nz} cells of this rank's block
/// velocity    : interleaved [cell][3] rows of local cells (may be null)
/// throws std::runtime_error on HDF5 failure.
void write_step(MPI_Comm comm,
                const std::string& file_prefix,
                int step, Real time,
                const std::array<Index,3>& global_dims,
                const std::array<Index,3>& offset,
                const std::array<Index,3>& local_dims,
                const math::Vector<Real,3>& origin,
                const math::Vector<Real,3>& spacing,
                const std::vector<MacroscopicFieldView>& scalar_fields,
                const Real* velocity,
                const GlobalDiagnostics* cluster = nullptr);

} // namespace dsmc
