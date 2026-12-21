"""
Reading and exploring remote CMIP6 and CMIP7 data
=================================================

This recipe demonstrates how to use cf-python to access and read remote
climate model datasets from CMIP6 and CMIP7. Using sea-surface height
(zos) from UKESM model simulations as an example, we explore how to
retrieve and work with data hosted by different climate data
infrastructures, without first downloading the datasets locally.

We then inspect the datasets' metadata, including their spatial grids
and temporal coordinates, to identify similarities and differences
between them. We also select a common time period, calculate time-mean
fields and visualise the results using cf-python and cf-plot.

Using datasets from different model versions and experiments also
highlights some of the considerations involved in comparing CMIP6 and
CMIP7 output. In particular, we examine how differences in model
configurations, ensemble members and data characteristics can
influence the results.
"""

# %%
# 1. Import the required packages:
import matplotlib.pyplot as plt

import cfplot as cfp
import cf

# %%
# 2. Read the sea-surface height (`zos`) fields from the CMIP7 and
# CMIP6 datasets:
base = "https://gws-access.jasmin.ac.uk/public/eds_ai/test-cfa/"
href_cmip7 = base + (
    "MIP-DRS7.CMIP7.ScenarioMIP.UKNCSP.UKESM1-3-LL."
    "scen7-vl.r4i1p1f1.glb.mon.zos.tavg-u-hxy-sea."
    "g126.v20261030.cr1.0.nca"
)
f_cmip7 = cf.read(href_cmip7)[0]
print(f_cmip7)

# Read a similar field from CMIP6 UKESM:
href_cmip6 = (
    "https://esgf-node.ornl.gov/thredds/dodsC/css03_data/CMIP6/"
    "ScenarioMIP/MOHC/UKESM1-0-LL/ssp119/r3i1p1f2/Omon/zos/gn/"
    "v20190830/zos_Omon_UKESM1-0-LL_ssp119_r3i1p1f2_gn_"
    "201501-204912.nc"
)
f_cmip6 = cf.read(href_cmip6)[0]
print(f_cmip6)


# %%
# 3. Inspect the grid metadata to establish whether the fields use
# the same spatial grid:. We see that they do, so there is no need for
# regridding.
grid_attributes = ("grid", "grid_label", "nominal_resolution")
for attribute in grid_attributes:
    print(f"{attribute}:")
    print(f"  CMIP6: {f_cmip6.get_property(attribute)}")
    print(f"  CMIP7: {f_cmip7.get_property(attribute)}")


# %%
# 4. Restrict both fields to their common time period. First, inspect
# their time coordinates:
print("CMIP7 time coordinate:")
print(f_cmip7.coordinate("T"))

print("CMIP6 time coordinate:")
print(f_cmip6.coordinate("T"))

# Select the common time period:
start = cf.dt("2022-01-01", calendar="360_day")
end = cf.dt("2049-12-30", calendar="360_day")

f7 = f_cmip7.subspace(T=cf.wi(start, end))
f6 = f_cmip6.subspace(T=cf.wi(start, end))

# Compare the time coordinate values and their bounds:
t7 = f7.coordinate("T")
t6 = f6.coordinate("T")

print("Time coordinates equal:", t7.data.equals(t6.data))
print(
    "Time coordinate bounds equal:",
    t7.bounds.data.equals(t6.bounds.data),
)

print("CMIP7 field:")
print(f7)

print("CMIP6 field:")
print(f6)


# %%
# 5. Calculate the time mean of each field:
f7_mean = f7.collapse("T: mean")
f6_mean = f6.collapse("T: mean")


# %%
# 6. Inspect the resulting time-mean fields:
print("CMIP7 time mean:")
print(f7_mean)

print("CMIP6 time mean:")
print(f6_mean)


# %%
# 7. Plot the time-mean sea-surface height fields for comparison:
cfp.cscale("cmp_b2r")
cfp.levs(min=-3.0, max=1.0, step=0.5)
with cfp.gfigure(rows=2, orientation="portrait"):
    # Add a title to the overall plot
    plt.suptitle(
        r"Time-mean sea-surface height ('zos', $\eta$)",
        fontsize=17,
    )

    cfp.gpos(1)
    cfp.con(
        f7_mean,
        lines=False,
        title="CMIP7: UKESM1-3-LL, scen7-vl, r4i1p1f1",
    )

    cfp.gpos(2)
    cfp.con(
        f6_mean,
        lines=False,
        title="CMIP6: UKESM1-0-LL, ssp119, r3i1p1f2",
    )
