"""
Surface radiation budget from EERIE catalogue data
==================================================

In this recipe, we will access hourly CORDEX-CMIP6 data from the
EERIE catalogue using its Kerchunk-backed cloud asset and cf-python.
Kerchunk enables remote access to the underlying data without need
to download the original files.

We will then calculate and plot
the net shortwave, net longwave and total radiative fluxes at the
surface. We will also calculate and visualise the surface shortwave
albedo using the upwelling and downwelling shortwave radiation fluxes.
"""

# %%
# 1. Import the required packages:
import requests

import cf
import cfplot as cfp


# %%
# 2. Configure Matplotlib to use LaTeX for text rendering and a serif
# font. This requires a local LaTeX installation with the relevant
# packages and tools available. If these are not installed, comment
# out the following step which defaults to using Matplotlib's default text
# rendering instead:
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
    }
)


# %%
# 3. Access the relevant dataset through the EERIE STAC catalogue.
# The dataset contains hourly CORDEX-CMIP6 data for the European
# EUR-12 domain, produced using the ICON-CLM model. We retrieve the
# dataset metadata and identify the asset containing the data itself:
response = requests.get(
    "https://eerie.cloud.dkrz.de/datasets/"
    "cordex-cmip6.DD.EUR-12.CLMcom-BTU.CNRM-ESM2-1."
    "historical.r1i1p1f2.ICON-CLM-202407-1-1.v1-r1.1hr/stac",
    timeout=30,
)
response.raise_for_status()
item = response.json()

# The dkrz-disk asset requires internal DKRZ access, so we use the
# eerie-cloud asset instead, which provides external access through
# a Kerchunk-backed endpoint:
asset = "eerie-cloud"
href = item["assets"][asset]["href"]


# %%
# 4. Read the dataset using cf-python. The eerie-cloud asset provides
# access to the underlying data through Kerchunk, which creates a
# virtual representation of the original files using references to
# their data locations. This allows cf-python to access the data
# remotely, retrieving only the required data rather than downloading
# the complete dataset.
#
# The dataset contains more than 500,000 hourly time points, so we
# will select a single time slice for the analyses and plots next.
f = cf.read(href)


# %%
# 5. Extract the four surface shortwave and longwave radiation fields,
# corresponding to upwelling and downwelling shortwave and longwave
# radiation:
upwell_short = f.select("surface_upwelling_shortwave_flux_in_air")[0]
upwell_long = f.select("surface_upwelling_longwave_flux_in_air")[0]
# Another way to access given fields is with the longhand 'select_by_identity':
downwell_short = f.select_by_identity(
    "surface_downwelling_shortwave_flux_in_air"
)[0]
downwell_long = f.select_by_identity(
    "surface_downwelling_longwave_flux_in_air"
)[0]


# %%
# 6. The fields are defined on a rotated latitude-longitude grid, with
# a grid spacing of approximately 0.11 degrees. We can obtain the
# rotated grid coordinates from the field and retrieve the rotated
# pole parameters from its coordinate reference:
lons = upwell_short.coordinate("grid_longitude")
lats = upwell_short.coordinate("grid_latitude")

cr = upwell_short.coordinate_reference()
parameters = cr.coordinate_conversion.parameters()

north_pole_latitude = parameters["grid_north_pole_latitude"]
north_pole_longitude = parameters["grid_north_pole_longitude"]


# %%
# 7. Choose the time index to use in the following analysis. A specific
# datetime could also be selected, but we use an integer index here
# for simplicity:
time_index = 900


# %%
# 8. Select the same time point from each radiation field, using
# integer indexing to extract the corresponding two-dimensional
# spatial fields:
upwell_short = upwell_short.subspace(T=[time_index]).squeeze()
upwell_long = upwell_long.subspace(T=[time_index]).squeeze()
downwell_short = downwell_short.subspace(T=[time_index]).squeeze()
downwell_long = downwell_long.subspace(T=[time_index]).squeeze()


# %%
# 9. Calculate the net shortwave and longwave radiation fluxes.
# These are defined as the difference between the downwelling and
# upwelling fluxes:
net_shortwave_radiation = downwell_short - upwell_short
net_longwave_radiation = downwell_long - upwell_long

# We can also calculate the total downwelling and upwelling
# radiation fluxes by adding their respective shortwave and
# longwave components:
downward_radiation_total = downwell_short + downwell_long
upward_radiation_total = upwell_short + upwell_long

# Finally, calculate the net surface radiation as the sum of the
# net shortwave and net longwave radiation:
net_surface_radiation = net_shortwave_radiation + net_longwave_radiation


# %%
# 10. Calculate the surface albedo as the ratio of upwelling to
# downwelling shortwave radiation. Albedo represents the fraction
# of incoming shortwave radiation reflected by the surface and
# is dimensionless. Zero values in the denominator are masked
# automatically by cf-plot when visualising the field:
surface_albedo = upwell_short / downwell_short


# %%
# 11. Update the metadata of the calculated fields to describe the
# quantities they represent. The net shortwave and longwave fields
# and the surface albedo have corresponding CF standard names,
# whereas the total upwelling and downwelling radiation fields do not so
# should be described using long names.
net_shortwave_radiation.standard_name = "surface_net_downward_shortwave_flux"
net_longwave_radiation.standard_name = "surface_net_downward_longwave_flux"
surface_albedo.standard_name = "surface_albedo"
# Setting a standard name can also be achieved in this way, which can be
# used more generally to set a property:
net_surface_radiation.set_property(
    "standard_name",
    "surface_net_downward_radiative_flux",
)
# Similarly with the long name, we can set it via assigning to the 'long_name'
# attribute or by setting the new value as a property with 'set_property':
downward_radiation_total.set_property(
    "long_name",
    "Total downwelling shortwave and longwave radiative flux",
)
upward_radiation_total.set_property(
    "long_name",
    "Total upwelling shortwave and longwave radiative flux",
)


# %%
# 12. Now plot the surface albedo
with cfp.gfigure(
    file="surface_albedo",
):
    cfp.mapset(proj="rotated")
    cfp.rgaxes(
        xpole=north_pole_longitude,
        ypole=north_pole_latitude,
        xvec=lons,
        yvec=lats,
    )

    cfp.cscale("WhiteYellowOrangeRed", ncols=10)
    # Use an off-white for the lowest colour to distinguish small
    # albedo values from missing data, which are shown in pure white.
    # This is done by overriding the first shade in the scale:
    cfp.plotvars.cs[0] = "#fffae6"
    cfp.levs(max=1.0, extend="max")

    cfp.con(
        surface_albedo,
        lines=False,
    )


# %%
# 13. Now configure and generate a 3 by 3 grid of contour plots to
# compare the original radiation fields with the quantities calculated
# from them. We use a sequential colour scale for the original fields,
# a diverging colour scale for the net fluxes, and a sequential colour
# scale for the total upwelling and downwelling radiation:
with cfp.gfigure(
    file="radiation_budget",
    rows=3,
    columns=3,
    top=0.92,
):
    # Use a regular string for the newline separator, rather than
    # including it in a raw string, so that it is interpreted as a
    # line break while preserving the LaTeX expressions:
    fields = [
        (
            downwell_short,
            r"$SW_{\downarrow}$" "\n" "Surface downwelling shortwave flux",
        ),
        (
            upwell_short,
            r"$SW_{\uparrow}$" "\n" "Surface upwelling shortwave flux",
        ),
        (
            net_shortwave_radiation,
            r"$SW_{\mathrm{net}} = "
            r"SW_{\downarrow} - SW_{\uparrow}$"
            "\n"
            "Surface net downward shortwave flux",
        ),
        (
            downwell_long,
            r"$LW_{\downarrow}$" "\n" "Surface downwelling longwave flux",
        ),
        (
            upwell_long,
            r"$LW_{\uparrow}$" "\n" "Surface upwelling longwave flux",
        ),
        (
            net_longwave_radiation,
            r"$LW_{\mathrm{net}} = "
            r"LW_{\downarrow} - LW_{\uparrow}$"
            "\n"
            "Surface net downward longwave flux",
        ),
        (
            downward_radiation_total,
            r"$R_{\downarrow} = "
            r"SW_{\downarrow} + LW_{\downarrow}$"
            "\n"
            "Total downwelling radiative flux",
        ),
        (
            upward_radiation_total,
            r"$R_{\uparrow} = "
            r"SW_{\uparrow} + LW_{\uparrow}$"
            "\n"
            "Total upwelling radiative flux",
        ),
        (
            net_surface_radiation,
            r"$R_{\mathrm{net}} = "
            r"SW_{\mathrm{net}} + LW_{\mathrm{net}} = "
            r"SW_{\downarrow} - SW_{\uparrow} + "
            r"LW_{\downarrow} - LW_{\uparrow}$"
            "\n"
            "Surface net downward radiative flux",
        ),
    ]

    for i, (field, title) in enumerate(fields, start=1):
        cfp.gpos(i)

        if i in (3, 6, 9):
            # Net fluxes can be positive or negative, so use a
            # diverging colour scale:
            cfp.cscale("cmp_b2r")
        elif i in (7, 8):
            # Total radiation fluxes use a sequential colour scale:
            cfp.cscale("WhiteYellowOrangeRed")
        else:
            # Original radiation fields use a sequential colour scale:
            cfp.cscale("magma")

        cfp.con(
            field,
            lines=False,
            colorbar_title=title,
        )

        # Reset the contour levels before plotting the next field:
        cfp.levs()

    datetime_value = upwell_short.coord("T").datetime_array.item(0)
    # Add an overall title describing the plotted quantities:
    plt.suptitle(
        r"Surface radiative fluxes (W m$^{-2}$), "
        f"measured and calculated, at {datetime_value}",
        fontsize=18,
    )
