"""Physical constants and default thermal parameters of StreamHeat (SI units unless stated)."""

SIGMA = 5.670374419e-8      # Stefan-Boltzmann constant, W m-2 K-4
TK = 273.15                 # 0 degC in K
RHO_W = 1000.0              # water density, kg m-3
CP_W = 4186.0               # specific heat of water, J kg-1 K-1
RHOC = RHO_W * CP_W         # volumetric heat capacity of water, J m-3 K-1
RHO_I = 917.0               # ice density, kg m-3
LF = 3.34e5                 # latent heat of fusion, J kg-1
RHOLF_I = RHO_I * LF        # latent heat per m3 of ice, J m-3
EPS_W = 0.97                # emissivity (and LW absorptivity) of water (Anderson 1954; Chapra 1997)
EPS_V = 0.96                # emissivity of riparian vegetation (Heat Source; Boyd & Kasper 2003)
ALB_W = 0.06                # daily-mean shortwave albedo of a water surface
U7_FROM_U10 = 0.961         # log-law ln(7/z0)/ln(10/z0), z0 = 1 mm
BOWEN_HPA = 0.6266          # Bowen coefficient 0.47 mmHg/K = 0.6266 hPa/K at 1013.25 hPa (Bowen 1926; Chapra 1997)
WF_A = 9.20 / 1.33322       # Brady, Graves & Geyer (1969) wind function 19.0 + 0.95 U7^2 cal cm-2 d-1 mmHg-1,
WF_B = 0.460 / 1.33322      #   = 9.20 + 0.460 U7^2 W m-2 mmHg-1 = 6.900 + 0.3451 U7^2 W m-2 hPa-1
KAPPA_GROUND = 0.6e-6 * 86400.0   # thermal diffusivity of saturated ground, m2/day (0.6e-6 m2/s)
GW_KERNEL_DAYS = 5 * 365    # conduction kernel length; the tail mass goes to the long-term mean
K_SED = 1.6                 # sediment thermal conductivity, W m-1 K-1 (QUAL2K default)
ALPHA_SED = 0.0064 / 3600.  # sediment thermal diffusivity, m2/s (QUAL2K default 0.0064 m2/h)
H_SED = 0.10                # active sediment layer thickness, m (QUAL2K default)
Z_DEEP = None               # deep-ground conduction below the sediment layer: off (QUAL2K convention); a number (m)
                            # turns on conduction to the groundwater temperature over that distance
ICE_H0 = 0.05               # ice thickness (m) at which half the surface is insulated (open fraction h0/(h0+h))
DAY = 86400.0

# Thermal parameters: name -> (default, low, high, unit, meaning). Generator priors are in generator.py.
THERMAL_PARAMS = {
    'SHADE':      (0.25, 0.0, 0.95, '-',      'effective riparian shade over the network (blocks SW; vegetation LW replaces sky LW)'),
    'WIND_FN':    (0.70, 0.15, 2.0, '-',      'multiplier on the Brady-Graves-Geyer wind function (sheltering, ERA5 wind bias)'),
    'AW':         (6.0, 2.0, 15.0, 'm (m3/s)^-0.5', 'width at mean flow W_m = AW * Q_m^0.5 (downstream hydraulic geometry)'),
    'VM':         (0.5, 0.1, 1.5, 'm/s',      'mean velocity at mean flow; depth D_m = Q_m / (W_m VM); width/depth = AW^2 VM'),
    'B_W':        (0.25, 0.05, 0.5, '-',      'at-a-station width exponent W ~ Q^B_W (Leopold & Maddock 1953)'),
    'F_D':        (0.40, 0.25, 0.6, '-',      'at-a-station depth exponent D ~ Q^F_D (Leopold & Maddock 1953)'),
    'NET':        (1.5, 0.3, 6.0, '-',        'network factor: exchange surface = NET x main-channel length x width'),
    'GW_OFFSET':  (1.0, -1.0, 3.0, 'degC',    'groundwater minus conductive ground temperature'),
    'GW_DEPTH':   (5.0, 0.5, 30.0, 'm',       'effective depth of the groundwater source (damps and lags the surface signal)'),
    'GW_SHARE':   (1.0, 0.0, 1.0, '-',        'share of the hydrology model baseflow that is deep groundwater (rest at soil temperature)'),
    'W_ADV':      (0.0, 0.0, 1.0, '-',        'weight of the advective recharge temperature in groundwater (0 = conduction only)'),
    'TAU_GW':     (365.0, 30.0, 2000.0, 'day', 'aquifer memory of the recharge temperature'),
    'SOIL_DEPTH': (0.5, 0.05, 2.0, 'm',       'effective depth of the interflow source'),
    'MELT_T':     (0.5, 0.0, 3.0, 'degC',     'temperature of snowmelt-derived runoff'),
    'TAU_QUICK':  (2.0, 0.5, 10.0, 'day',     'memory of the melt share in quickflow'),
    'TAU_INTER':  (10.0, 2.0, 60.0, 'day',    'memory of the melt share in interflow'),
}
THERMAL_NAMES = list(THERMAL_PARAMS)
# GR4J has no groundwater store: its routing-store outflow is booked half soil, half groundwater by default.
GW_SHARE_DEFAULT = {'hbv': 1.0, 'sacsma': 1.0, 'vic_lite': 1.0, 'gr4j': 0.5, 'none': 1.0}
