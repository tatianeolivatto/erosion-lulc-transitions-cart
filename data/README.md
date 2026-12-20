# Data

Two tabular datasets with the same 3,093 sites (1,393 erosion and 1,700 non-erosion), differing only in the spatial unit used to summarise land cover. Rows are in the same order in both files.

| File | Spatial unit |
|---|---|
| `d_HCA.csv` | Hydrological contributing area (HCA) delineated from the DEM |
| `d_B100.csv` | Circular buffer of 100 m radius around the site |

## Columns

| Column | Description |
|---|---|
| `FID` | Row index exported from the GIS (not used in modelling) |
| `IDENTIFICA` | Label in the source inventory: `RAVINA` (rill/ravine), `BOÇOROCA` (gully) or `SEM_EROSAO` (sampled non-erosion site). Not used in modelling |
| `CID` | Site identifier |
| `Class` | Response variable: 1 = erosion, 0 = non-erosion |
| `VALUE` | (`d_HCA.csv` only) GIS join key, equal to the site identifier. Not used in modelling |
| `VALUE_101` ... `VALUE_2626` | Area, in m², occupied by each land-cover transition class inside the unit |

The scripts divide each row by its total, so the model uses proportions that sum to 1.

## Transition codes

The code is *initial class x 100 + final class* between 1990 and 2010, using five aggregated MapBiomas classes: forest (FO), shrubland (HS), agriculture (FA), non-vegetated (NV) and water (WA).

| Initial \ final | Forest | Shrubland | Agriculture | Non-vegetated | Water |
|---|---|---|---|---|---|
| Forest | `VALUE_101` FO_FO | `VALUE_110` FO_HS | `VALUE_114` FO_FA | `VALUE_122` FO_NV | `VALUE_126` FO_WA |
| Shrubland | `VALUE_1001` HS_FO | `VALUE_1010` HS_HS | `VALUE_1014` HS_FA | `VALUE_1022` HS_NV | `VALUE_1026` HS_WA |
| Agriculture | `VALUE_1401` FA_FO | `VALUE_1410` FA_HS | `VALUE_1414` FA_FA | `VALUE_1422` FA_NV | `VALUE_1426` FA_WA |
| Non-vegetated | `VALUE_2201` NV_FO | `VALUE_2210` NV_HS | `VALUE_2214` NV_FA | `VALUE_2222` NV_NV | `VALUE_2226` NV_WA |
| Water | `VALUE_2601` WA_FO | `VALUE_2610` WA_HS | `VALUE_2614` WA_FA | `VALUE_2622` WA_NV | `VALUE_2626` WA_WA |

## Sources

- Erosion points: IPT (2012), Cadastro de Pontos de Erosao e Inundacao no Estado de Sao Paulo (features observed in 2010).
- Land cover: MapBiomas Collection 9, 30 m, years 1990 and 2010 (https://mapbiomas.org).
- Elevation: state digital elevation model (CATI, 2016), derived from SRTM.
- Urban areas: 2010 Brazilian Census urban sectors (IBGE, 2010).

## License

Derived data in this folder: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Please also acknowledge the original sources above.
