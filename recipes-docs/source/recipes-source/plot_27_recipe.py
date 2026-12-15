"""
Conveniently access uncompressed CF data in an xarray Dataset.

Opening a CF-compressed dataset directly with xarray does not provide
the uncompressed view of the data. Reading it with cf.read and
converting it with cf.to_xarray provides convenient access to
uncompressed CF data in xarray, backed by lazy Dask arrays:

    f = cf.read(<datasets>)
    ds = cf.to_xarray(f)

This recipe demonstrates this workflow using significant wave height
observations from the Marine Institute's Irish Wave Buoys dataset. The
data are stored using the CF contiguous-ragged representation of a
timeSeries DSG.

The recipe downloads a subset of the observations,
inspects their compressed and uncompressed representations, compares
the resulting xarray Dataset with one opened directly using xarray,
and plots the time series for each buoy station.
"""

# 1. Imports
from urllib.parse import quote
from urllib.request import urlretrieve

import cf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

# 2. Get remote data via an ERDDAP tabledap request
base_url = (
    "https://erddap.marine.ie/erddap/tabledap/"
    "IWaveBNetwork.ncCF"
)

query = (
    "station_id,time,SignificantWaveHeight"
    "&time>=2024-01-01T00:00:00Z"
    "&time<=2024-02-01T00:00:00Z"
)

url = base_url + "?" + quote(query, safe="&,=")
urlretrieve(url, "irish_wave_buoys.nc")

# 3. Read the CF-compressed dataset using cf-python and xarray
f = cf.read("irish_wave_buoys.nc")
print("CF fields:")
print(f)
f[0].dump()

xr_ds = xr.open_dataset("irish_wave_buoys.nc")

# 4. Inspect the original compressed representation with cf-python
print("Compression type:")
print(f[0].data.get_compression_type())

print("Compressed data:")
print(f[0].data.compressed_array)

# 5. Inspect the uncompressed representation with cf-python
print("Uncompressed data:")
print(f[0].array)

# 6. Inspect the dataset opened directly with xarray
print("Dataset opened directly with xarray:\n\n", xr_ds)

# 7. Convert the cf-python Fields to xarray and inspect the result
ds = cf.to_xarray(f)
print("Dataset converted from cf-python to xarray:\n\n", ds)

# 8. Compare dataset dimensions
if dict(xr_ds.sizes) != dict(ds.sizes):
    print("Different dataset dimensions:")
    print("  Opened directly:", dict(xr_ds.sizes))
    print("  Converted:", dict(ds.sizes))

# 9. Compare variable dimensions, shapes and data types
for name, var in xr_ds.variables.items():
    if name not in ds.variables:
        print(f"\n{name}: present only in directly opened dataset")
        continue

    converted = ds[name]

    if (var.dims, var.shape, var.dtype) != (
        converted.dims,
        converted.shape,
        converted.dtype,
    ):
        print(f"\n{name}:")
        print(
            f"  Opened directly: dims={var.dims}, "
            f"shape={var.shape}, dtype={var.dtype}"
        )
        print(
            f"  Converted:       dims={converted.dims}, "
            f"shape={converted.shape}, dtype={converted.dtype}"
        )

xr_ds.close()

# 10. Plot the converted xarray Dataset
plt.style.use("petroff10")
fig, ax = plt.subplots(figsize=(8, 6))

for station in range(ds.sizes["timeseries"]):
    # Convert Unix timestamps to UTC datetimes
    time = pd.to_datetime(
        ds["time"].isel(timeseries=station).compute().values,
        unit="s",
        utc=True,
    )

    height = (
        ds["SignificantWaveHeight"]
        .isel(timeseries=station)
        .compute()
        .values
    )

    # Exclude missing time and measurement values
    valid = time.notna() & np.isfinite(height)

    if not valid.any():
        continue

    ax.scatter(
        time[valid],
        height[valid],
        label=f"Station {station + 1}",
        s=8,  # reduce marker size to distinguish markers better
    )

ax.set(
    title="Significant wave height at each station",
    xlabel="Time (UTC)",
    ylabel=(
        "Significant wave height "
        f"({ds['SignificantWaveHeight'].attrs['units']})"
    ),
)

ax.legend()
ax.grid(True, alpha=0.3)
fig.autofmt_xdate()
fig.tight_layout()

fig.savefig("compression_xarray_conv_recipe.png")
plt.show()
