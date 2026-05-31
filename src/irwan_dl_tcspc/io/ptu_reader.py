"""PicoQuant PTU file reader for TCSPC data from Becker & Hickl / PicoQuant systems."""
import struct
import numpy as np
from pathlib import Path


def read_ptu(filepath: str | Path) -> dict:
    """
    Read a PicoQuant PTU TCSPC file.
    Returns dict: {t, decay, resolution_ns, n_photons, metadata}
    """
    path = Path(filepath)
    raw = path.read_bytes()
    # PTU header ends at TTTR marker
    marker_pos = raw.find(b"TTTR")
    if marker_pos == -1:
        # Try reading as simple binary histogram (Becker & Hickl .dat)
        raise ValueError(f"Not a PTU file: {path.name}")
    header_bytes = raw[:marker_pos]
    header_text = header_bytes.decode("ascii", errors="ignore")
    metadata = {}
    for line in header_text.split("\n"):
        line = line.strip()
        if "=" in line:
            k, _, v = line.partition("=")
            metadata[k.strip()] = v.strip()
    # Parse resolution and bins
    resolution_ns = float(metadata.get("MeasDesc_Resolution", "8e-12")) * 1e9
    n_bins = int(metadata.get("MeasDesc_GlobalResolution", "4096"))
    if n_bins <= 0:
        n_bins = 4096
    # TTTR data starts 8 bytes after marker
    data_start = marker_pos + 8
    records = np.frombuffer(raw[data_start:], dtype=np.uint32)
    # T3 mode bit layout: [31]=special, [30:28]=channel, [27:16]=dtime, [15:0]=nsync
    dtime = (records >> 16) & 0x0FFF
    channel = (records >> 28) & 0x0F
    special = (records >> 31) & 0x01
    # Filter photons (special=0, channel=0 or 1 for typical dual-channel setup)
    photon_mask = (special == 0)
    ch0_times = dtime[photon_mask & (channel == 0)]
    # Build histogram
    max_bin = min(n_bins, 4096)
    decay, _ = np.histogram(ch0_times, bins=max_bin, range=(0, max_bin))
    t_arr = np.arange(len(decay)) * resolution_ns
    return {
        "t": t_arr,
        "decay": decay.astype(float),
        "resolution_ns": resolution_ns,
        "n_photons": int(photon_mask.sum()),
        "metadata": metadata,
        "source_file": str(path),
    }


def read_bh_dat(filepath: str | Path) -> dict:
    """Read Becker & Hickl SPC-150 .dat histogram file (simple binary format)."""
    path = Path(filepath)
    data = np.fromfile(str(path), dtype=np.float32)
    if len(data) < 2:
        raise ValueError(f"Empty .dat file: {path.name}")
    # B&H DAT files are typically 4096 bins with metadata prefix
    # Detect if first 4 bytes are header
    n_bins = min(len(data), 4096)
    decay = data[:n_bins].astype(float)
    t_arr = np.arange(n_bins) * (25.0 / n_bins)  # default: 25 ns window → 6 ps/bin for 4096
    return {"t": t_arr, "decay": decay, "resolution_ns": 25.0/n_bins,
            "n_photons": int(decay.sum()), "metadata": {}, "source_file": str(path)}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        try:
            if filepath.endswith(".ptu"):
                data = read_ptu(filepath)
            elif filepath.endswith(".dat"):
                data = read_bh_dat(filepath)
            else:
                raise ValueError(f"Unknown format: {filepath}")
            print(f"Loaded: {data['n_photons']} photons, {data['resolution_ns']:.4f} ns/bin")
            print(f"Bins: {len(data['t'])}, peak: {data['decay'].max():.0f}")
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
    else:
        print("Usage: ptu_reader.py <file.ptu|file.dat>")
        print("Supports: PicoQuant PTU, Becker & Hickl DAT")
