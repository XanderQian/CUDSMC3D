// src/hdf5_writer.cpp — collective HDF5 write + XDMF generation.
#include <hdf5.h>
#include <array>
#include <cstdio>
#include <filesystem>
#include "core/format_compat.hpp"
#include <fstream>
#include <stdexcept>
#include "io/hdf5_writer.hpp"

namespace dsmc {

namespace {

void h5_check(herr_t e, const char* what) {
    if (e < 0) throw std::runtime_error(std::string("HDF5: ") + what);
}

struct H5Guard {           // RAII for an hid_t
    hid_t id;
    ~H5Guard() { if (id >= 0) H5Idec_ref(id); }
};

/// Write one scalar dataset collectively (contiguous block hyperslab).
void write_dataset(hid_t file, hid_t dxpl, const char* name,
                   const std::array<Index,3>& gd,
                   const std::array<Index,3>& off,
                   const std::array<Index,3>& ld,
                   const Real* data) {
    const hsize_t g[3] = {(hsize_t)gd[2], (hsize_t)gd[1], (hsize_t)gd[0]}; // z,y,x
    const hsize_t o[3] = {(hsize_t)off[2], (hsize_t)off[1], (hsize_t)off[0]};
    const hsize_t c[3] = {(hsize_t)ld[2], (hsize_t)ld[1], (hsize_t)ld[0]};

    hid_t fspace = H5Screate_simple(3, g, nullptr);
    hid_t mspace = H5Screate_simple(3, c, nullptr);
    H5Sselect_hyperslab(fspace, H5S_SELECT_SET, o, nullptr, c, nullptr);

    hid_t dset = H5Dcreate2(file, name, H5T_IEEE_F64LE, fspace,
                            H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dset < 0) throw std::runtime_error(std::string("H5Dcreate ") + name);
    h5_check(H5Dwrite(dset, H5T_NATIVE_DOUBLE, mspace, fspace, dxpl, data),
             "H5Dwrite");
    H5Dclose(dset); H5Sclose(mspace); H5Sclose(fspace);
}

/// Interleaved vector dataset {nz, ny, nx, 3}.
void write_vector(hid_t file, hid_t dxpl, const char* name,
                  const std::array<Index,3>& gd,
                  const std::array<Index,3>& off,
                  const std::array<Index,3>& ld,
                  const Real* data) {
    const hsize_t g[4] = {(hsize_t)gd[2], (hsize_t)gd[1], (hsize_t)gd[0], 3};
    const hsize_t o[4] = {(hsize_t)off[2], (hsize_t)off[1], (hsize_t)off[0], 0};
    const hsize_t c[4] = {(hsize_t)ld[2], (hsize_t)ld[1], (hsize_t)ld[0], 3};

    hid_t fspace = H5Screate_simple(4, g, nullptr);
    hid_t mspace = H5Screate_simple(4, c, nullptr);
    H5Sselect_hyperslab(fspace, H5S_SELECT_SET, o, nullptr, c, nullptr);

    hid_t dset = H5Dcreate2(file, name, H5T_IEEE_F64LE, fspace,
                            H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dset < 0) throw std::runtime_error(std::string("H5Dcreate ") + name);
    h5_check(H5Dwrite(dset, H5T_NATIVE_DOUBLE, mspace, fspace, dxpl, data),
             "H5Dwrite velocity");
    H5Dclose(dset); H5Sclose(mspace); H5Sclose(fspace);
}

std::string xdmf_text(const std::string& h5_basename,
                      const std::array<Index,3>& gd,
                      const Vec<Real,3>& origin, const Vec<Real,3>& dx,
                      Real time,
                      const std::vector<FieldOut>& fields, bool has_vel,
                      const GlobalDiagnostics* cluster) {
    // XDMF lists dims slowest-first: (nz, ny, nx)
    std::string cells = fmt::format("{} {} {}", gd[2], gd[1], gd[0]);
    std::string nodes = fmt::format("{} {} {}", gd[2]+1, gd[1]+1, gd[0]+1);

    std::string s;
    s += "<?xml version=\"1.0\" ?>\n<Xdmf Version=\"3.0\">\n<Domain>\n";
    s += fmt::format("<Grid Name=\"dsmc\" GridType=\"Uniform\">\n"
                     "<Time Value=\"{}\"/>\n", time);
    s += fmt::format("<Topology TopologyType=\"3DCORECTMesh\" "
                     "Dimensions=\"{}\"/>\n", nodes);
    s += "<Geometry GeometryType=\"ORIGIN_DXDYDZ\">\n";
    s += fmt::format("<DataItem Format=\"XML\" Dimensions=\"3\">{} {} {}"
                     "</DataItem>\n", origin[2], origin[1], origin[0]);
    s += fmt::format("<DataItem Format=\"XML\" Dimensions=\"3\">{} {} {}"
                     "</DataItem>\n", dx[2], dx[1], dx[0]);
    s += "</Geometry>\n";
    for (const auto& f : fields) {
        s += fmt::format(
            "<Attribute Name=\"{}\" AttributeType=\"Scalar\" Center=\"Cell\">\n"
            "<DataItem Format=\"HDF\" Dimensions=\"{}\">{}:{}</DataItem>\n"
            "</Attribute>\n", f.name, cells, h5_basename, f.name);
    }
    if (has_vel) {
        s += fmt::format(
            "<Attribute Name=\"velocity\" AttributeType=\"Vector\" "
            "Center=\"Cell\">\n<DataItem Format=\"HDF\" "
            "Dimensions=\"{} 3\">{}:velocity</DataItem>\n</Attribute>\n",
            cells, h5_basename);
    }
    if (cluster) {
        s += fmt::format("<Information Name=\"max_rpdim\" Value=\"{}\"/>\n"
                         "<Information Name=\"n_rpdim_clip\" Value=\"{}\"/>\n",
                         cluster->max_rpdim, cluster->n_rpdim_clip);
    }
    s += "</Grid>\n</Domain>\n</Xdmf>\n";
    return s;
}

std::string basename_of(const std::string& p) {
    const auto pos = p.find_last_of('/');
    return pos == std::string::npos ? p : p.substr(pos + 1);
}

} // namespace

void write_step(MPI_Comm comm,
                const std::string& file_prefix,
                int step, Real time,
                const std::array<Index,3>& global_dims,
                const std::array<Index,3>& offset,
                const std::array<Index,3>& local_dims,
                const Vec<Real,3>& origin,
                const Vec<Real,3>& spacing,
                const std::vector<FieldOut>& scalar_fields,
                const Real* velocity,
                const GlobalDiagnostics* cluster) {
    const std::string h5   = fmt::format("{}_{:06d}.h5",   file_prefix, step);
    const std::string xdmf = fmt::format("{}_{:06d}.xdmf", file_prefix, step);

    // output_prefix may name a not-yet-existing directory
    if (const auto parent = std::filesystem::path(h5).parent_path();
        !parent.empty())
        std::filesystem::create_directories(parent);

    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    h5_check(H5Pset_fapl_mpio(fapl, comm, MPI_INFO_NULL), "fapl_mpio");
    hid_t dxpl = H5Pcreate(H5P_DATASET_XFER);
    h5_check(H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_COLLECTIVE), "dxpl_mpio");

    hid_t file = H5Fcreate(h5.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
    if (file < 0) throw std::runtime_error("H5Fcreate " + h5);

    // root attributes: step, time
    {
        hid_t a = H5Screate(H5S_SCALAR);
        hid_t at = H5Acreate2(file, "step", H5T_NATIVE_INT, a,
                              H5P_DEFAULT, H5P_DEFAULT);
        h5_check(H5Awrite(at, H5T_NATIVE_INT, &step), "attr step");
        H5Aclose(at);
        at = H5Acreate2(file, "time", H5T_NATIVE_DOUBLE, a,
                        H5P_DEFAULT, H5P_DEFAULT);
        h5_check(H5Awrite(at, H5T_NATIVE_DOUBLE, &time), "attr time");
        H5Aclose(at);
        if (cluster) {
            at = H5Acreate2(file, "max_rpdim", H5T_NATIVE_DOUBLE, a, H5P_DEFAULT, H5P_DEFAULT);
            h5_check(H5Awrite(at, H5T_NATIVE_DOUBLE, &cluster->max_rpdim), "attr max_rpdim");
            H5Aclose(at);
            at = H5Acreate2(file, "n_rpdim_clip", H5T_NATIVE_INT64, a, H5P_DEFAULT, H5P_DEFAULT);
            h5_check(H5Awrite(at, H5T_NATIVE_INT64, &cluster->n_rpdim_clip), "attr n_rpdim_clip");
            H5Aclose(at);
        }
        H5Sclose(a);
    }

    for (const auto& f : scalar_fields)
        write_dataset(file, dxpl, f.name.c_str(), global_dims, offset,
                      local_dims, f.data);
    if (velocity)
        write_vector(file, dxpl, "velocity", global_dims, offset,
                     local_dims, velocity);

    h5_check(H5Fclose(file), "H5Fclose");
    H5Pclose(dxpl); H5Pclose(fapl);

    int rank = 0; MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        std::ofstream o(xdmf);
        o << xdmf_text(basename_of(h5), global_dims, origin, spacing,
                       time, scalar_fields, velocity != nullptr, cluster);
    }
    MPI_Barrier(comm);
}

} // namespace dsmc
