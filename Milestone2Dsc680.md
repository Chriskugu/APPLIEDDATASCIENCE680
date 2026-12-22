# Milestone 2 – Draft White Paper
## State of California - Oral Health Professional Supply and Non-Traumatic Dental Emergency Department Visits
## Primary source: https://data.chhs.ca.gov/dataset/oral-health-provider-supply-and-non-traumatic-dental-emergency-department-visits
### Course: APPLIED OF DATA SCIENCE DSC680
### Student: Christian j. TOUKA YAKAM
### Date: December 2026

# I.) Data Cleaning 

### I.1) Import the Python libraries & Download the CSV file



```python
import pandas as pd
import numpy as np
from pathlib import Path

# Use the downloaded HCAI CSV file
local = Path(
    "oral-health-professional-supply-and-non-traumatic-"
    "dental-emergency-department-visits.csv"
)

# Verify that the file exists
print("File exists:", local.exists())

# Load the dataset
raw = pd.read_csv(local, dtype=str)

# Display information
print("\nRaw shape:", raw.shape)

print("\nColumns:")
print(raw.columns.tolist())

print("\nFirst five rows:")
print(raw.head().to_string(index=False))
```

    File exists: True
    
    Raw shape: (232, 12)
    
    Columns:
    ['county', 'ohwd_region', 'diag_group', 'EDRate', 'statewideEDRate', 'dentistRate', 'statewideDentRate', 'OHProvRate', 'statewideOHProvRate', 'binED', 'binDentrate', 'binOHProv']
    
    First five rows:
     county      ohwd_region                                                             diag_group       EDRate statewideEDRate  dentistRate statewideDentRate   OHProvRate statewideOHProvRate                               binED                       binDentrate                                          binOHProv
    Alameda Greater Bay Area                                                          Dental caries 80.965039821    141.47387733 73.033272543      49.803156928 93.228772303        119.10246298 Less than 150 ED Visits per 100,000        60-79 Dentists per 100,000        75-99 Oral Health Professionals per 100,000
    Alameda Greater Bay Area                                Diseases of pulp and periapical tissues 104.94338244    288.10793958 73.155299732      49.964142362 93.594853869         119.3911535 Less than 150 ED Visits per 100,000        60-79 Dentists per 100,000        75-99 Oral Health Professionals per 100,000
    Alameda Greater Bay Area Loss of teeth and similar disorders of teeth and supporting structures 182.06456581    227.56555799 78.463482449      53.001218424 99.147090963        126.04759486       150-299 ED Visits per 100,000        60-79 Dentists per 100,000        75-99 Oral Health Professionals per 100,000
    Alameda Greater Bay Area                                                Other dental conditions  286.3978123    341.06511914 83.771665165      55.847308286 104.82135525        132.19491894       150-299 ED Visits per 100,000        80-99 Dentists per 100,000      100-124 Oral Health Professionals per 100,000
     Alpine           Sierra                                                          Dental caries            0    141.47387733            0      49.803156928            0        119.10246298 Less than 150 ED Visits per 100,000 Less than 20 Dentists per 100,000 Less than 25 Oral Health Professionals per 100,000
    


```python

```

### I.2) Inspect and standardize


```python

```


```python
fields = ['county','ohwd_region','diag_group','EDRate','dentistRate','OHProvRate']
assert set(fields).issubset(raw.columns), 'Source schema changed: inspect column names'
df = raw[fields].copy()
for c in df.columns:
    df[c] = df[c].astype('string').str.strip().replace({'':pd.NA,'N/A':pd.NA,'NA':pd.NA,'*':pd.NA})
for c in ['EDRate','dentistRate','OHProvRate']:
    df[c] = pd.to_numeric(df[c].str.replace(',','',regex=False), errors='coerce')
    df.loc[df[c] < 0,c] = np.nan
print('Missing observations by field:')
print(df.isna().sum())
```

    Missing observations by field:
    county         0
    ohwd_region    0
    diag_group     0
    EDRate         0
    dentistRate    0
    OHProvRate     0
    dtype: int64
    


```python

```

### I.3) Remove unusable records and investigate duplication


```python

```


```python
before = len(df)
df = df.dropna(subset=['county','ohwd_region','diag_group','EDRate']).copy()
print('Rows removed for missing key/target:',before-len(df))
before = len(df)
df = df.drop_duplicates().copy()
print('Exact duplicates removed:',before-len(df))
conflicts = df[df.duplicated(['county','diag_group'],keep=False)]
if len(conflicts):
    print(conflicts.sort_values(['county','diag_group']).head(20))
    raise ValueError('Conflicting county+diagnosis rows: investigate before modeling')
print('Cleaned shape:',df.shape)
print('County count:',df.county.nunique(), 'Diagnosis groups:',df.diag_group.nunique())
print('Missing predictors:',df[['dentistRate','OHProvRate']].isna().sum().to_dict())
print(df.describe(include='all'))
df.to_csv('california_dental_ed_cleaned.csv', index=False)
```

    Rows removed for missing key/target: 0
    Exact duplicates removed: 0
    Cleaned shape: (232, 6)
    County count: 58 Diagnosis groups: 4
    Missing predictors: {'dentistRate': 0, 'OHProvRate': 0}
             county ohwd_region     diag_group       EDRate  dentistRate  OHProvRate
    count       232         232            232        232.0        232.0       232.0
    unique       58          10              4         <NA>         <NA>        <NA>
    top     Alameda    Northern  Dental caries         <NA>         <NA>        <NA>
    freq          4          72             58         <NA>         <NA>        <NA>
    mean        NaN         NaN            NaN   249.553124    52.153956  124.184033
    std         NaN         NaN            NaN   185.614394     23.64002   40.610152
    min         NaN         NaN            NaN          0.0          0.0         0.0
    25%         NaN         NaN            NaN   123.996532    35.687998   98.330307
    50%         NaN         NaN            NaN   208.549781    49.936069  119.600538
    75%         NaN         NaN            NaN   335.093319    65.207604  150.660814
    max         NaN         NaN            NaN  1516.203704   123.973977  231.162149
    

## II .) HCAI Data Intake, Cleaning and Merge

##  1. Import the Python libraries & Load the datasets


```python
# Install Packages & Import the Python libraries 

from pathlib import Path
import pandas as pd
import numpy as np
from IPython.display import display, Markdown

OUT = Path.cwd()
PRIMARY_URL = ("https://data.chhs.ca.gov/dataset/fd6fe1cc-a973-4318-98fb-ed58b73f3d9b/"
               "resource/372e2501-eae0-4458-9936-eb6e85a4e89f/download/oral_health_ed_providers.csv")
PAYER_URL = ("https://data.chhs.ca.gov/dataset/fd6fe1cc-a973-4318-98fb-ed58b73f3d9b/"
             "resource/33d9f567-4f0c-45e9-8700-0c5e3cd6a358/download/oral_health_ed_payers.csv")
print('Working folder:', OUT)
print('pandas version:', pd.__version__)

```

    Working folder: C:\Users\chris\ApplieDataScience680\milestone2
    pandas version: 2.3.0
    

## 2. Read both public CSVs


```python
# download both CSVs from the HCAI page into the same folder

def load_csv(local_name, url):
    path = OUT / local_name
    source = str(path) if path.exists() else url
    try:
        frame = pd.read_csv(source, dtype=str, keep_default_na=True, encoding='utf-8-sig')
    except Exception as exc:
        raise RuntimeError(f"Could not read {local_name}. Save the official HCAI CSV beside this notebook. Original error: {exc}") from exc
    frame.columns = frame.columns.str.strip()
    print(f"{local_name}: source={source}; shape={frame.shape}")
    display(frame.head(3))
    return frame

primary_raw = load_csv('oral-health-professional-supply-and-non-traumatic-dental-emergency-department-visits.csv', PRIMARY_URL)
payer_raw = load_csv('funding-source-for-non-traumatic-dental-emergency-department-visits.csv', PAYER_URL)
raw_n = len(primary_raw)
raw_payer_n = len(payer_raw)
```

    oral-health-professional-supply-and-non-traumatic-dental-emergency-department-visits.csv: source=C:\Users\chris\ApplieDataScience680\milestone2\oral-health-professional-supply-and-non-traumatic-dental-emergency-department-visits.csv; shape=(232, 12)
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>county</th>
      <th>ohwd_region</th>
      <th>diag_group</th>
      <th>EDRate</th>
      <th>statewideEDRate</th>
      <th>dentistRate</th>
      <th>statewideDentRate</th>
      <th>OHProvRate</th>
      <th>statewideOHProvRate</th>
      <th>binED</th>
      <th>binDentrate</th>
      <th>binOHProv</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Dental caries</td>
      <td>80.965039821</td>
      <td>141.47387733</td>
      <td>73.033272543</td>
      <td>49.803156928</td>
      <td>93.228772303</td>
      <td>119.10246298</td>
      <td>Less than 150 ED Visits per 100,000</td>
      <td>60-79 Dentists per 100,000</td>
      <td>75-99 Oral Health Professionals per 100,000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Diseases of pulp and periapical tissues</td>
      <td>104.94338244</td>
      <td>288.10793958</td>
      <td>73.155299732</td>
      <td>49.964142362</td>
      <td>93.594853869</td>
      <td>119.3911535</td>
      <td>Less than 150 ED Visits per 100,000</td>
      <td>60-79 Dentists per 100,000</td>
      <td>75-99 Oral Health Professionals per 100,000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Loss of teeth and similar disorders of teeth a...</td>
      <td>182.06456581</td>
      <td>227.56555799</td>
      <td>78.463482449</td>
      <td>53.001218424</td>
      <td>99.147090963</td>
      <td>126.04759486</td>
      <td>150-299 ED Visits per 100,000</td>
      <td>60-79 Dentists per 100,000</td>
      <td>75-99 Oral Health Professionals per 100,000</td>
    </tr>
  </tbody>
</table>
</div>


    funding-source-for-non-traumatic-dental-emergency-department-visits.csv: source=C:\Users\chris\ApplieDataScience680\milestone2\funding-source-for-non-traumatic-dental-emergency-department-visits.csv; shape=(240, 4)
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>ohwd_region</th>
      <th>diag_group</th>
      <th>payer</th>
      <th>percentED</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Central Coast</td>
      <td>Dental caries</td>
      <td>All Other Payers</td>
      <td>0.0017221584</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Central Coast</td>
      <td>Dental caries</td>
      <td>Medi-Cal</td>
      <td>0.6354764638</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Central Coast</td>
      <td>Dental caries</td>
      <td>Medicare</td>
      <td>0.1021814007</td>
    </tr>
  </tbody>
</table>
</div>


## 3. Inspect schema, missing data and duplicates


```python
# A county may appear in multiple rows because different diagnosis groups are reported

def inspect(name, df):
    print(f'\n--- {name} ---')
    print('Rows and columns:', df.shape)
    print('Columns:', list(df.columns))
    print('Missing by column:')
    print(df.isna().sum().to_string())
    print('Exact duplicate rows:', int(df.duplicated().sum()))

inspect('Primary', primary_raw)
inspect('Payer', payer_raw)
require_primary = ['county','ohwd_region','diag_group','EDRate','dentistRate','OHProvRate']
require_payer = ['ohwd_region','diag_group','payer','percentED']
for name, frame, fields in [('Primary', primary_raw, require_primary), ('Payer', payer_raw, require_payer)]:
    missing = [c for c in fields if c not in frame.columns]
    if missing:
        raise ValueError(f'{name} is missing required columns: {missing}')
```

    
    --- Primary ---
    Rows and columns: (232, 12)
    Columns: ['county', 'ohwd_region', 'diag_group', 'EDRate', 'statewideEDRate', 'dentistRate', 'statewideDentRate', 'OHProvRate', 'statewideOHProvRate', 'binED', 'binDentrate', 'binOHProv']
    Missing by column:
    county                 0
    ohwd_region            0
    diag_group             0
    EDRate                 0
    statewideEDRate        0
    dentistRate            0
    statewideDentRate      0
    OHProvRate             0
    statewideOHProvRate    0
    binED                  0
    binDentrate            0
    binOHProv              0
    Exact duplicate rows: 0
    
    --- Payer ---
    Rows and columns: (240, 4)
    Columns: ['ohwd_region', 'diag_group', 'payer', 'percentED']
    Missing by column:
    ohwd_region    0
    diag_group     0
    payer          0
    percentED      0
    Exact duplicate rows: 0
    

## 4. Clean the primary workforce / ED dataset

Missing workforce predictors are kept as missing for later imputation fitted on training folds. A duplicated county × diagnosis key is reported and rejected instead of silently overwriting records.


```python


def clean_text(df, columns):
    for col in columns:
        df[col] = df[col].astype('string').str.strip()
        df[col] = df[col].replace('', pd.NA)
    return df

def to_numeric(col):
    return pd.to_numeric(col.astype('string').str.replace(',', '', regex=False).str.strip(), errors='coerce')

primary = primary_raw.copy()
primary = clean_text(primary, ['county','ohwd_region','diag_group'])
number_cols = ['EDRate','dentistRate','OHProvRate', 'statewideEDRate','statewideDentRate','statewideOHProvRate']
for col in number_cols:
    if col in primary:
        primary[col] = to_numeric(primary[col])
primary_before_dedupe = len(primary)
primary = primary.drop_duplicates().copy()
primary_exact_drops = primary_before_dedupe - len(primary)
primary_before_missing = len(primary)
primary = primary.dropna(subset=['county','ohwd_region','diag_group','EDRate']).copy()
primary_missing_drops = primary_before_missing - len(primary)
invalid_rates = (primary['EDRate'] < 0).sum()
if invalid_rates:
    raise ValueError(f'{invalid_rates} negative ED rates. Review source records before continuing.')
for col in ['dentistRate','OHProvRate']:
    print(f'Missing {col} values remaining:', int(primary[col].isna().sum()))
    if (primary[col].dropna() < 0).any():
        raise ValueError(f'Negative values detected in {col}; investigate before modeling.')
conflicts = primary.duplicated(['county','diag_group'], keep=False)
print('Primary rows with repeated county+diagnosis:', int(conflicts.sum()))
if conflicts.any():
    display(primary.loc[conflicts].sort_values(['county','diag_group']).head(15))
    raise ValueError('Non-unique county+diagnosis records require manual review. Stopping safely.')
cleaned_n = len(primary)
print(f'Primary: raw={raw_n}; exact duplicates removed={primary_exact_drops}; missing essential keys/target removed={primary_missing_drops}; cleaned={cleaned_n}')
print('Primary unique counties:', primary['county'].nunique())
print('Primary unique diagnosis groups:', primary['diag_group'].nunique())

```

    Missing dentistRate values remaining: 0
    Missing OHProvRate values remaining: 0
    Primary rows with repeated county+diagnosis: 0
    Primary: raw=232; exact duplicates removed=0; missing essential keys/target removed=0; cleaned=232
    Primary unique counties: 58
    Primary unique diagnosis groups: 4
    

## 5. Clean the payer CSV and prepare a safe join

We preserve distinct payer categories as separate columns and merge at region × diagnosis level. Any conflicting duplicate payer records stop execution for manual investigation (rather than silently summing percentages).


```python
payers = payer_raw.copy()
payers = clean_text(payers, ['ohwd_region','diag_group','payer'])
payers['percentED'] = to_numeric(payers['percentED'].astype('string').str.replace('%','',regex=False))
payer_before_dedupe = len(payers)
payers = payers.drop_duplicates().copy()
payer_exact_drops = payer_before_dedupe - len(payers)
payer_before_missing = len(payers)
payers = payers.dropna(subset=['ohwd_region','diag_group','payer','percentED']).copy()
payer_missing_drops = payer_before_missing - len(payers)
if ((payers['percentED'] < 0) | (payers['percentED'] > 100)).any():
    # If HCAI uses proportions (0..1), this range is also valid; do not alter values blindly.
    raise ValueError('Payer shares outside 0..100; inspect source data.')
for df in (primary, payers):
    df['join_region'] = df['ohwd_region'].astype('string').str.strip().str.casefold()
    df['join_diag'] = df['diag_group'].astype('string').str.strip().str.casefold()

payer_conflicts = payers.duplicated(['join_region','join_diag','payer'], keep=False)
print('Conflicting payer key records:', int(payer_conflicts.sum()))
if payer_conflicts.any():
    display(payers.loc[payer_conflicts].head(15))
    raise ValueError('Ambiguous payer rows; inspect source before the merge.')
print(f'Payers: raw={raw_payer_n}; exact duplicates removed={payer_exact_drops}; missing required fields removed={payer_missing_drops}; cleaned={len(payers)}')
print('Payer categories:', sorted(payers['payer'].dropna().unique().tolist()))
payer_wide = payers.pivot(index=['join_region','join_diag'], columns='payer', values='percentED')
payer_wide.columns = ['payer_share_' + str(name).strip().lower().replace(' ', '_').replace('/', '_') for name in payer_wide.columns]
payer_wide = payer_wide.reset_index()
print('Payer-wide region × diagnosis rows:', len(payer_wide))
display(payer_wide.head(3))
```

    Conflicting payer key records: 0
    Payers: raw=240; exact duplicates removed=0; missing required fields removed=0; cleaned=240
    Payer categories: ['All Other Payers', 'Medi-Cal', 'Medicare', 'Other Government', 'Private Health Insurance', 'Self-Pay or Uninsured']
    Payer-wide region × diagnosis rows: 40
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>join_region</th>
      <th>join_diag</th>
      <th>payer_share_all_other_payers</th>
      <th>payer_share_medi-cal</th>
      <th>payer_share_medicare</th>
      <th>payer_share_other_government</th>
      <th>payer_share_private_health_insurance</th>
      <th>payer_share_self-pay_or_uninsured</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>central coast</td>
      <td>dental caries</td>
      <td>0.001722</td>
      <td>0.635476</td>
      <td>0.102181</td>
      <td>0.008611</td>
      <td>0.202067</td>
      <td>0.049943</td>
    </tr>
    <tr>
      <th>1</th>
      <td>central coast</td>
      <td>diseases of pulp and periapical tissues</td>
      <td>0.001699</td>
      <td>0.605505</td>
      <td>0.126062</td>
      <td>0.011213</td>
      <td>0.206252</td>
      <td>0.049269</td>
    </tr>
    <tr>
      <th>2</th>
      <td>central coast</td>
      <td>loss of teeth and similar disorders of teeth a...</td>
      <td>0.00473</td>
      <td>0.585871</td>
      <td>0.123263</td>
      <td>0.013597</td>
      <td>0.222288</td>
      <td>0.050251</td>
    </tr>
  </tbody>
</table>
</div>


## 6. Merge and verify observation counts

We use a left merge to preserve all cleaned primary observations and print how many records matched. Payer columns represent region-level context copied across counties in the same region, not county-specific payer estimates.


```python
merged = primary.merge(
    payer_wide, on=['join_region','join_diag'], how='left',
    validate='many_to_one', indicator=True
)
merge_counts = merged['_merge'].value_counts().to_dict()
print('Merge indicator:', merge_counts)
print('Primary cleaned rows:', cleaned_n)
print('Merged rows:', len(merged))
assert len(merged) == cleaned_n, 'Unexpected row multiplication or loss in merge.'
print('Unmatched primary records:', int((merged['_merge'] == 'left_only').sum()))
merged = merged.drop(columns=['join_region','join_diag','_merge'])
print('Final missing values by column:')
print(merged.isna().sum().to_string())
display(merged.head(5))
```

    Merge indicator: {'both': 232, 'left_only': 0, 'right_only': 0}
    Primary cleaned rows: 232
    Merged rows: 232
    Unmatched primary records: 0
    Final missing values by column:
    county                                  0
    ohwd_region                             0
    diag_group                              0
    EDRate                                  0
    statewideEDRate                         0
    dentistRate                             0
    statewideDentRate                       0
    OHProvRate                              0
    statewideOHProvRate                     0
    binED                                   0
    binDentrate                             0
    binOHProv                               0
    payer_share_all_other_payers            0
    payer_share_medi-cal                    0
    payer_share_medicare                    0
    payer_share_other_government            0
    payer_share_private_health_insurance    0
    payer_share_self-pay_or_uninsured       0
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>county</th>
      <th>ohwd_region</th>
      <th>diag_group</th>
      <th>EDRate</th>
      <th>statewideEDRate</th>
      <th>dentistRate</th>
      <th>statewideDentRate</th>
      <th>OHProvRate</th>
      <th>statewideOHProvRate</th>
      <th>binED</th>
      <th>binDentrate</th>
      <th>binOHProv</th>
      <th>payer_share_all_other_payers</th>
      <th>payer_share_medi-cal</th>
      <th>payer_share_medicare</th>
      <th>payer_share_other_government</th>
      <th>payer_share_private_health_insurance</th>
      <th>payer_share_self-pay_or_uninsured</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Dental caries</td>
      <td>80.96504</td>
      <td>141.473877</td>
      <td>73.033273</td>
      <td>49.803157</td>
      <td>93.228772</td>
      <td>119.102463</td>
      <td>Less than 150 ED Visits per 100,000</td>
      <td>60-79 Dentists per 100,000</td>
      <td>75-99 Oral Health Professionals per 100,000</td>
      <td>0.001928</td>
      <td>0.617046</td>
      <td>0.136136</td>
      <td>0.013498</td>
      <td>0.133822</td>
      <td>0.09757</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Diseases of pulp and periapical tissues</td>
      <td>104.943382</td>
      <td>288.10794</td>
      <td>73.1553</td>
      <td>49.964142</td>
      <td>93.594854</td>
      <td>119.391154</td>
      <td>Less than 150 ED Visits per 100,000</td>
      <td>60-79 Dentists per 100,000</td>
      <td>75-99 Oral Health Professionals per 100,000</td>
      <td>0.002303</td>
      <td>0.548198</td>
      <td>0.148451</td>
      <td>0.011747</td>
      <td>0.204653</td>
      <td>0.084648</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Loss of teeth and similar disorders of teeth a...</td>
      <td>182.064566</td>
      <td>227.565558</td>
      <td>78.463482</td>
      <td>53.001218</td>
      <td>99.147091</td>
      <td>126.047595</td>
      <td>150-299 ED Visits per 100,000</td>
      <td>60-79 Dentists per 100,000</td>
      <td>75-99 Oral Health Professionals per 100,000</td>
      <td>0.002497</td>
      <td>0.556484</td>
      <td>0.134148</td>
      <td>0.014896</td>
      <td>0.206475</td>
      <td>0.0855</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Other dental conditions</td>
      <td>286.397812</td>
      <td>341.065119</td>
      <td>83.771665</td>
      <td>55.847308</td>
      <td>104.821355</td>
      <td>132.194919</td>
      <td>150-299 ED Visits per 100,000</td>
      <td>80-99 Dentists per 100,000</td>
      <td>100-124 Oral Health Professionals per 100,000</td>
      <td>0.004473</td>
      <td>0.415683</td>
      <td>0.220546</td>
      <td>0.017225</td>
      <td>0.290541</td>
      <td>0.051532</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Alpine</td>
      <td>Sierra</td>
      <td>Dental caries</td>
      <td>0.0</td>
      <td>141.473877</td>
      <td>0.0</td>
      <td>49.803157</td>
      <td>0.0</td>
      <td>119.102463</td>
      <td>Less than 150 ED Visits per 100,000</td>
      <td>Less than 20 Dentists per 100,000</td>
      <td>Less than 25 Oral Health Professionals per 100...</td>
      <td>0.0</td>
      <td>0.652174</td>
      <td>0.124224</td>
      <td>0.012422</td>
      <td>0.164596</td>
      <td>0.046584</td>
    </tr>
  </tbody>
</table>
</div>


## 7. Export the analysis dataset

The saved file is ready for EDA. For predictive modeling, use EDRate as the target and start with dentistRate, OHProvRate, and diag_group as predictor candidates. Exclude binED, statewideEDRate, and payer_share_* columns from the primary predictive analysis to avoid outcome-derived information leakage. Split model validation by county.


```python
output_path = OUT / 'analysis_county_ntdc.csv'
merged.to_csv(output_path, index=False)
print('Saved:', output_path.resolve())
print('Saved rows:', len(merged), 'columns:', len(merged.columns))
reloaded = pd.read_csv(output_path)
assert reloaded.shape == merged.shape, 'Saved file shape differs from in-memory data.'
print('Reload sanity check passed:', reloaded.shape)
```

    Saved: C:\Users\chris\ApplieDataScience680\milestone2\analysis_county_ntdc.csv
    Saved rows: 232 columns: 18
    Reload sanity check passed: (232, 18)
    

## 8. summary (raw → cleaned → merged)

The HCAI workforce/ED CSV initially contained [raw] records. After removing [duplicate] exact duplicates and [missing] rows without required geographic, diagnosis, or target information, [cleaned] primary records remained. The source payer data contained [payer raw] records and were reshaped into region-by-diagnosis payer share columns. A validated many-to-one left join retained [merged] county-by-diagnosis observations, with [unmatched] unmatched payer records. The merged dataset was exported as analysis_county_ntdc.csv. Payer shares will be used for descriptive interpretation only, not as machine-learning predictors.


```python
report = f"""### Observed row counts 

| Stage | Rows |
|:--|--:|
| Primary raw CSV | {raw_n:,} |
| Primary exact duplicates removed | {primary_exact_drops:,} |
| Primary missing key / target rows removed | {primary_missing_drops:,} |
| Primary cleaned | {cleaned_n:,} |
| Payer raw CSV | {raw_payer_n:,} |
| Payer exact duplicates removed | {payer_exact_drops:,} |
| Payer missing field rows removed | {payer_missing_drops:,} |
| Payer cleaned (long format) | {len(payers):,} |
| Payer (region × diagnosis wide format) | {len(payer_wide):,} |
| Final merged county × diagnosis dataset | {len(merged):,} |
| Primary records without payer match | {merge_counts.get('left_only', 0):,} |

**Saved output:** `{output_path.name}`.
"""
display(Markdown(report))
# Save the actual Markdown so it can be copied into the course paper.
(OUT / 'step3_row_count_summary.md').write_text(report, encoding='utf-8')
print('Saved row-count Markdown:', OUT / 'step3_row_count_summary.md')
```


### Observed row counts 

| Stage | Rows |
|:--|--:|
| Primary raw CSV | 232 |
| Primary exact duplicates removed | 0 |
| Primary missing key / target rows removed | 0 |
| Primary cleaned | 232 |
| Payer raw CSV | 240 |
| Payer exact duplicates removed | 0 |
| Payer missing field rows removed | 0 |
| Payer cleaned (long format) | 240 |
| Payer (region × diagnosis wide format) | 40 |
| Final merged county × diagnosis dataset | 232 |
| Primary records without payer match | 0 |

**Saved output:** `analysis_county_ntdc.csv`.



    Saved row-count Markdown: C:\Users\chris\ApplieDataScience680\milestone2\step3_row_count_summary.md
    


```python

```

# 9. Regression Modeling and Evaluation


```python
# 1. Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("Libraries imported successfully!")

# 2. Load Your Dataset

# Load the cleaned dataset

df = pd.read_csv("analysis_county_ntdc.csv")

print("Dataset shape:", df.shape)

print("\nFirst five observations:")
display(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

# 3. Select the Target and Predictor Variables

# Select predictor variables

X = df[
    [
        "dentistRate",
        "OHProvRate",
        "diag_group"
    ]
]

# Select target variable

y = df["EDRate"]

# Identify counties for grouped validation

groups = df["county"]

print("Predictor variables:")
print(X.columns.tolist())

print("\nTarget variable:")
print(y.name)

print("\nNumber of counties:")
print(groups.nunique())

# 4. Prepare the Data

# Numerical predictors

numeric_features = [
    "dentistRate",
    "OHProvRate"
]

# Categorical predictors

categorical_features = [
    "diag_group"
]

# Create preprocessing pipeline

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            SimpleImputer(strategy="median"),
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

print("Preprocessing pipeline created successfully!")

# Define regression models

models = {
    "Mean Baseline": DummyRegressor(),

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=5,
        min_samples_leaf=3,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.05,
        random_state=42
    )
}

print("Regression models initialized successfully!")


```

    Libraries imported successfully!
    Dataset shape: (232, 18)
    
    First five observations:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>county</th>
      <th>ohwd_region</th>
      <th>diag_group</th>
      <th>EDRate</th>
      <th>statewideEDRate</th>
      <th>dentistRate</th>
      <th>statewideDentRate</th>
      <th>OHProvRate</th>
      <th>statewideOHProvRate</th>
      <th>binED</th>
      <th>binDentrate</th>
      <th>binOHProv</th>
      <th>payer_share_all_other_payers</th>
      <th>payer_share_medi-cal</th>
      <th>payer_share_medicare</th>
      <th>payer_share_other_government</th>
      <th>payer_share_private_health_insurance</th>
      <th>payer_share_self-pay_or_uninsured</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Dental caries</td>
      <td>80.965040</td>
      <td>141.473877</td>
      <td>73.033273</td>
      <td>49.803157</td>
      <td>93.228772</td>
      <td>119.102463</td>
      <td>Less than 150 ED Visits per 100,000</td>
      <td>60-79 Dentists per 100,000</td>
      <td>75-99 Oral Health Professionals per 100,000</td>
      <td>0.001928</td>
      <td>0.617046</td>
      <td>0.136136</td>
      <td>0.013498</td>
      <td>0.133822</td>
      <td>0.097570</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Diseases of pulp and periapical tissues</td>
      <td>104.943382</td>
      <td>288.107940</td>
      <td>73.155300</td>
      <td>49.964142</td>
      <td>93.594854</td>
      <td>119.391154</td>
      <td>Less than 150 ED Visits per 100,000</td>
      <td>60-79 Dentists per 100,000</td>
      <td>75-99 Oral Health Professionals per 100,000</td>
      <td>0.002303</td>
      <td>0.548198</td>
      <td>0.148451</td>
      <td>0.011747</td>
      <td>0.204653</td>
      <td>0.084648</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Loss of teeth and similar disorders of teeth a...</td>
      <td>182.064566</td>
      <td>227.565558</td>
      <td>78.463482</td>
      <td>53.001218</td>
      <td>99.147091</td>
      <td>126.047595</td>
      <td>150-299 ED Visits per 100,000</td>
      <td>60-79 Dentists per 100,000</td>
      <td>75-99 Oral Health Professionals per 100,000</td>
      <td>0.002497</td>
      <td>0.556484</td>
      <td>0.134148</td>
      <td>0.014896</td>
      <td>0.206475</td>
      <td>0.085500</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Alameda</td>
      <td>Greater Bay Area</td>
      <td>Other dental conditions</td>
      <td>286.397812</td>
      <td>341.065119</td>
      <td>83.771665</td>
      <td>55.847308</td>
      <td>104.821355</td>
      <td>132.194919</td>
      <td>150-299 ED Visits per 100,000</td>
      <td>80-99 Dentists per 100,000</td>
      <td>100-124 Oral Health Professionals per 100,000</td>
      <td>0.004473</td>
      <td>0.415683</td>
      <td>0.220546</td>
      <td>0.017225</td>
      <td>0.290541</td>
      <td>0.051532</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Alpine</td>
      <td>Sierra</td>
      <td>Dental caries</td>
      <td>0.000000</td>
      <td>141.473877</td>
      <td>0.000000</td>
      <td>49.803157</td>
      <td>0.000000</td>
      <td>119.102463</td>
      <td>Less than 150 ED Visits per 100,000</td>
      <td>Less than 20 Dentists per 100,000</td>
      <td>Less than 25 Oral Health Professionals per 100...</td>
      <td>0.000000</td>
      <td>0.652174</td>
      <td>0.124224</td>
      <td>0.012422</td>
      <td>0.164596</td>
      <td>0.046584</td>
    </tr>
  </tbody>
</table>
</div>


    
    Dataset information:
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 232 entries, 0 to 231
    Data columns (total 18 columns):
     #   Column                                Non-Null Count  Dtype  
    ---  ------                                --------------  -----  
     0   county                                232 non-null    object 
     1   ohwd_region                           232 non-null    object 
     2   diag_group                            232 non-null    object 
     3   EDRate                                232 non-null    float64
     4   statewideEDRate                       232 non-null    float64
     5   dentistRate                           232 non-null    float64
     6   statewideDentRate                     232 non-null    float64
     7   OHProvRate                            232 non-null    float64
     8   statewideOHProvRate                   232 non-null    float64
     9   binED                                 232 non-null    object 
     10  binDentrate                           232 non-null    object 
     11  binOHProv                             232 non-null    object 
     12  payer_share_all_other_payers          232 non-null    float64
     13  payer_share_medi-cal                  232 non-null    float64
     14  payer_share_medicare                  232 non-null    float64
     15  payer_share_other_government          232 non-null    float64
     16  payer_share_private_health_insurance  232 non-null    float64
     17  payer_share_self-pay_or_uninsured     232 non-null    float64
    dtypes: float64(12), object(6)
    memory usage: 32.8+ KB
    
    Missing values:
    county                                  0
    ohwd_region                             0
    diag_group                              0
    EDRate                                  0
    statewideEDRate                         0
    dentistRate                             0
    statewideDentRate                       0
    OHProvRate                              0
    statewideOHProvRate                     0
    binED                                   0
    binDentrate                             0
    binOHProv                               0
    payer_share_all_other_payers            0
    payer_share_medi-cal                    0
    payer_share_medicare                    0
    payer_share_other_government            0
    payer_share_private_health_insurance    0
    payer_share_self-pay_or_uninsured       0
    dtype: int64
    Predictor variables:
    ['dentistRate', 'OHProvRate', 'diag_group']
    
    Target variable:
    EDRate
    
    Number of counties:
    58
    Preprocessing pipeline created successfully!
    Regression models initialized successfully!
    

# 9.1 Perform Five-Fold Cross-Validation


```python
# 1. Perform Five-Fold Cross-Validation

# Define grouped cross-validation

cv = GroupKFold(n_splits=5)

print("Five-fold grouped cross-validation initialized!")

# 2. Train and Evaluate the Models
# Store model evaluation results

results = []

predictions = {}

# Train and evaluate each model

for model_name, model in models.items():

    print(f"\nEvaluating: {model_name}")

    # Create complete modeling pipeline

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    # Generate cross-validated predictions

    y_pred = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        groups=groups
    )

    # Calculate evaluation metrics

    mae = mean_absolute_error(y, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y, y_pred)
    )

    r2 = r2_score(y, y_pred)

    # Store results

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    predictions[model_name] = y_pred

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²: {r2:.3f}")

# Create results DataFrame

results_df = pd.DataFrame(results)

print("\nFinal Model Comparison:")

display(results_df.round(3))

# 3. Identify the Best Model

# Identify the model with the lowest RMSE

best_model = results_df.loc[
    results_df["RMSE"].idxmin()
]

print("BEST PERFORMING MODEL")
print("----------------------")

print("Model:", best_model["Model"])

print(f"MAE: {best_model['MAE']:.2f}")

print(f"RMSE: {best_model['RMSE']:.2f}")

print(f"R²: {best_model['R2']:.3f}")


```

    Five-fold grouped cross-validation initialized!
    
    Evaluating: Mean Baseline
    MAE: 135.95
    RMSE: 189.48
    R²: -0.047
    
    Evaluating: Linear Regression
    MAE: 111.50
    RMSE: 170.63
    R²: 0.151
    
    Evaluating: Random Forest
    MAE: 115.96
    RMSE: 176.37
    R²: 0.093
    
    Evaluating: Gradient Boosting
    MAE: 119.37
    RMSE: 180.42
    R²: 0.051
    
    Final Model Comparison:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>MAE</th>
      <th>RMSE</th>
      <th>R2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Mean Baseline</td>
      <td>135.948</td>
      <td>189.484</td>
      <td>-0.047</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Linear Regression</td>
      <td>111.503</td>
      <td>170.627</td>
      <td>0.151</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Random Forest</td>
      <td>115.958</td>
      <td>176.366</td>
      <td>0.093</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Gradient Boosting</td>
      <td>119.372</td>
      <td>180.423</td>
      <td>0.051</td>
    </tr>
  </tbody>
</table>
</div>


    BEST PERFORMING MODEL
    ----------------------
    Model: Linear Regression
    MAE: 111.50
    RMSE: 170.63
    R²: 0.151
    


```python

```

## 9.2 Visualize Model Performance


```python
# 1. Visualize Model Performance

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="RMSE",
    color="steelblue"
)

plt.title("Regression Model Performance Comparison")

plt.xlabel("Regression Models")

plt.ylabel("RMSE (ED Visits per 100,000)")

plt.xticks(rotation=20)

plt.tight_layout()

plt.show()


# 2. Compare Actual and Predicted ED Visit Rates

# Select predictions from the best model

best_model_name = best_model["Model"]

best_predictions = predictions[best_model_name]

plt.figure(figsize=(8, 6))

plt.scatter(
    y,
    best_predictions,
    alpha=0.6
)

# Add perfect prediction reference line

minimum = min(y.min(), best_predictions.min())
maximum = max(y.max(), best_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual ED Visit Rate")

plt.ylabel("Predicted ED Visit Rate")

plt.title(
    f"Actual vs Predicted ED Visits: {best_model_name}"
)

plt.tight_layout()

plt.show()

#  Calculate Correlations

from scipy.stats import pearsonr, spearmanr

# Variables to analyze
variables = [
    "dentistRate",
    "OHProvRate"
]

# Calculate correlations

from scipy.stats import pearsonr, spearmanr

for variable in ["dentistRate", "OHProvRate"]:

    pearson_r, pearson_p = pearsonr(
        df[variable],
        df["EDRate"]
    )

    spearman_r, spearman_p = spearmanr(
        df[variable],
        df["EDRate"]
    )

    print(f"\nVariable: {variable}")

    print(
        f"Pearson r = {pearson_r:.3f}, "
        f"p = {pearson_p:.4f}"
    )

    print(
        f"Spearman r = {spearman_r:.3f}, "
        f"p = {spearman_p:.4f}"
    )

# 3. Dentist Supply and ED Utilization

plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="dentistRate",
    y="EDRate",
    scatter_kws={"alpha": 0.6},
    line_kws={"color": "red"}
)

plt.title("Dentist Supply vs. Dental ED Utilization")
plt.xlabel("Dentist Supply per 100,000 Population")
plt.ylabel("ED Visits per 100,000 Population")

plt.tight_layout()
plt.show()

# 5.  Regional ED Utilization

regional_rates = (
    df.groupby("ohwd_region")["EDRate"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12, 6))

regional_rates.plot(kind="bar", color="steelblue")

plt.title("Average Dental ED Visit Rates by California Region")
plt.xlabel("California Region")
plt.ylabel("Mean ED Visits per 100,000")
plt.xticks(rotation=45, ha="right")

plt.tight_layout()
plt.show()
```


    
![png](output_41_0.png)
    



    
![png](output_41_1.png)
    



    ---------------------------------------------------------------------------

    KeyError                                  Traceback (most recent call last)

    File ~\Dsc530\Lib\site-packages\pandas\core\indexes\base.py:3812, in Index.get_loc(self, key)
       3811 try:
    -> 3812     return self._engine.get_loc(casted_key)
       3813 except KeyError as err:
    

    File pandas/_libs/index.pyx:167, in pandas._libs.index.IndexEngine.get_loc()
    

    File pandas/_libs/index.pyx:196, in pandas._libs.index.IndexEngine.get_loc()
    

    File pandas/_libs/hashtable_class_helper.pxi:7088, in pandas._libs.hashtable.PyObjectHashTable.get_item()
    

    File pandas/_libs/hashtable_class_helper.pxi:7096, in pandas._libs.hashtable.PyObjectHashTable.get_item()
    

    KeyError: 'dentistRate'

    
    The above exception was the direct cause of the following exception:
    

    KeyError                                  Traceback (most recent call last)

    Cell In[82], line 82
         77 from scipy.stats import pearsonr, spearmanr
         79 for variable in ["dentistRate", "OHProvRate"]:
         81     pearson_r, pearson_p = pearsonr(
    ---> 82         df[variable],
         83         df["EDRate"]
         84     )
         86     spearman_r, spearman_p = spearmanr(
         87         df[variable],
         88         df["EDRate"]
         89     )
         91     print(f"\nVariable: {variable}")
    

    File ~\Dsc530\Lib\site-packages\pandas\core\frame.py:4107, in DataFrame.__getitem__(self, key)
       4105 if self.columns.nlevels > 1:
       4106     return self._getitem_multilevel(key)
    -> 4107 indexer = self.columns.get_loc(key)
       4108 if is_integer(indexer):
       4109     indexer = [indexer]
    

    File ~\Dsc530\Lib\site-packages\pandas\core\indexes\base.py:3819, in Index.get_loc(self, key)
       3814     if isinstance(casted_key, slice) or (
       3815         isinstance(casted_key, abc.Iterable)
       3816         and any(isinstance(x, slice) for x in casted_key)
       3817     ):
       3818         raise InvalidIndexError(key)
    -> 3819     raise KeyError(key) from err
       3820 except TypeError:
       3821     # If we have a listlike key, _check_indexing_error will raise
       3822     #  InvalidIndexError. Otherwise we fall through and re-raise
       3823     #  the TypeError.
       3824     self._check_indexing_error(key)
    

    KeyError: 'dentistRate'




# 9.3 Residuals for Linear Regression


```python
# step 1: Calculate residuals for Linear Regression

# Retrieve predictions from the Linear Regression model
linear_predictions = predictions["Linear Regression"]

# Calculate residuals
residuals = y - linear_predictions

# Display summary statistics
print("Residual Summary Statistics")
print("---------------------------")

print(f"Mean Residual: {np.mean(residuals):.2f}")
print(f"Standard Deviation: {np.std(residuals):.2f}")
print(f"Minimum Residual: {np.min(residuals):.2f}")
print(f"Maximum Residual: {np.max(residuals):.2f}")

```

    Residual Summary Statistics
    ---------------------------
    Mean Residual: -1.39
    Standard Deviation: 170.62
    Minimum Residual: -342.06
    Maximum Residual: 1264.13
    


```python
# Step 2: Create Residual Plot

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

# Plot residuals against predicted ED visit rates
plt.scatter(
    linear_predictions,
    residuals,
    alpha=0.6,
    color="steelblue",
    edgecolor="black"
)

# Add horizontal reference line at zero
plt.axhline(
    y=0,
    color="red",
    linestyle="--",
    linewidth=2
)

# Add chart labels
plt.title(
    "Residual Analysis: Linear Regression",
    fontsize=14
)

plt.xlabel(
    "Predicted ED Visit Rate (per 100,000)",
    fontsize=12
)

plt.ylabel(
    "Residuals (Actual - Predicted)",
    fontsize=12
)

plt.grid(alpha=0.3)

plt.tight_layout()

plt.show()
```


    
![png](output_45_0.png)
    



```python
# Step 3: Residual Distribution

import seaborn as sns

plt.figure(figsize=(10, 6))

sns.histplot(
    residuals,
    bins=25,
    kde=True,
    color="steelblue"
)

plt.axvline(
    x=0,
    color="red",
    linestyle="--",
    linewidth=2
)

plt.title(
    "Distribution of Linear Regression Residuals",
    fontsize=14
)

plt.xlabel(
    "Residuals (Actual - Predicted)",
    fontsize=12
)

plt.ylabel(
    "Frequency",
    fontsize=12
)

plt.tight_layout()

plt.show()
```


    
![png](output_46_0.png)
    



```python
# Step 4: Identify observations with the largest errors

residual_results = df[
    ["county", "diag_group", "EDRate"]
].copy()

# Add predicted values
residual_results["Predicted_EDRate"] = linear_predictions

# Calculate residuals
residual_results["Residual"] = (
    residual_results["EDRate"]
    - residual_results["Predicted_EDRate"]
)

# Calculate absolute errors
residual_results["Absolute_Error"] = (
    residual_results["Residual"].abs()
)

# Sort observations by largest errors
largest_errors = residual_results.sort_values(
    by="Absolute_Error",
    ascending=False
)

print("Top 10 Observations With Largest Prediction Errors")

display(largest_errors.head(10))
```

    Top 10 Observations With Largest Prediction Errors
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>county</th>
      <th>diag_group</th>
      <th>EDRate</th>
      <th>Predicted_EDRate</th>
      <th>Residual</th>
      <th>Absolute_Error</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>97</th>
      <td>Modoc</td>
      <td>Diseases of pulp and periapical tissues</td>
      <td>1516.203704</td>
      <td>252.076775</td>
      <td>1264.126929</td>
      <td>1264.126929</td>
    </tr>
    <tr>
      <th>29</th>
      <td>Del Norte</td>
      <td>Diseases of pulp and periapical tissues</td>
      <td>1206.585476</td>
      <td>279.398485</td>
      <td>927.186991</td>
      <td>927.186991</td>
    </tr>
    <tr>
      <th>210</th>
      <td>Trinity</td>
      <td>Loss of teeth and similar disorders of teeth a...</td>
      <td>757.386079</td>
      <td>212.981758</td>
      <td>544.404321</td>
      <td>544.404321</td>
    </tr>
    <tr>
      <th>208</th>
      <td>Trinity</td>
      <td>Dental caries</td>
      <td>594.641963</td>
      <td>122.551570</td>
      <td>472.090393</td>
      <td>472.090393</td>
    </tr>
    <tr>
      <th>99</th>
      <td>Modoc</td>
      <td>Other dental conditions</td>
      <td>763.888889</td>
      <td>313.854756</td>
      <td>450.034133</td>
      <td>450.034133</td>
    </tr>
    <tr>
      <th>185</th>
      <td>Siskiyou</td>
      <td>Diseases of pulp and periapical tissues</td>
      <td>669.550412</td>
      <td>266.806802</td>
      <td>402.743610</td>
      <td>402.743610</td>
    </tr>
    <tr>
      <th>89</th>
      <td>Mendocino</td>
      <td>Diseases of pulp and periapical tissues</td>
      <td>692.505305</td>
      <td>297.989065</td>
      <td>394.516241</td>
      <td>394.516241</td>
    </tr>
    <tr>
      <th>28</th>
      <td>Del Norte</td>
      <td>Dental caries</td>
      <td>507.442490</td>
      <td>136.682101</td>
      <td>370.760389</td>
      <td>370.760389</td>
    </tr>
    <tr>
      <th>183</th>
      <td>Sierra</td>
      <td>Other dental conditions</td>
      <td>125.391850</td>
      <td>467.449228</td>
      <td>-342.057378</td>
      <td>342.057378</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Alpine</td>
      <td>Other dental conditions</td>
      <td>85.106383</td>
      <td>405.951156</td>
      <td>-320.844773</td>
      <td>320.844773</td>
    </tr>
  </tbody>
</table>
</div>



```python

```

## Analysis, Results, and Interpretation


```python

```

Figure 1. Regression Model Performance Comparison

The first visualization compares the Root Mean Squared Error (RMSE) of the four evaluated models. RMSE measures the magnitude of prediction errors, with lower values indicating better predictive performance.

The results demonstrate that Linear Regression achieved the lowest RMSE of 170.63, followed by Random Forest Regression at 176.37 and Gradient Boosting Regression at 180.42. The mean baseline produced the highest RMSE of 189.48.

These findings indicate that all three regression models improved predictive performance compared with the baseline. However, Linear Regression demonstrated the strongest overall performance.

This result is important because more complex machine learning algorithms do not necessarily provide better predictions than simpler statistical methods. Although Random Forest and Gradient Boosting can capture nonlinear relationships, they did not outperform Linear Regression in this analysis.

The results suggest that the available workforce and diagnosis-related variables may not provide sufficient information for complex models to achieve substantial improvements in predictive accuracy.

The Linear Regression model also achieved an R² of 0.151, indicating that its predictions captured approximately 15.1% of the variation in emergency department utilization relative to the overall mean baseline. This relatively low value suggests that additional factors beyond workforce availability and diagnosis categories are needed to explain differences in dental emergency department utilization.

Figure 2. Actual Versus Predicted ED Visits Using Linear Regression

The second visualization compares observed emergency department visit rates with the values predicted by the Linear Regression model.

The horizontal axis represents actual emergency department visit rates, while the vertical axis represents predicted rates. The red dashed diagonal line represents perfect prediction, where the predicted value equals the observed value.

The scatterplot reveals several important findings.

First, many observations are concentrated within actual emergency department visit rates of approximately 0 to 500 visits per 100,000 population. Within this range, the predictions generally follow the direction of the observed values, although considerable variation remains.

Second, the model demonstrates difficulty predicting counties and diagnosis groups with unusually high emergency department utilization. For example, observations with actual rates exceeding 1,000 visits per 100,000 population were predicted at substantially lower levels.

This pattern indicates that the model tends to underestimate exceptionally high emergency department visit rates.

Third, the predictions are concentrated within a narrower range than the observed values. This suggests that the model does not adequately capture the full variation in emergency department utilization, particularly among counties with unusually high utilization.

These findings are consistent with the model's relatively modest R² value and indicate that important explanatory factors may be missing from the current dataset.

From a public health perspective, this limitation is particularly important because counties with exceptionally high emergency department utilization may represent communities requiring greater attention and resources.

If a predictive model systematically underestimates utilization in these communities, relying exclusively on its predictions could lead to an incomplete assessment of oral healthcare needs.

Therefore, model predictions should be interpreted alongside observed utilization rates and additional public health indicators.

Figure 3: Dentist Supply Versus Dental Emergency Department Utilization

The scatterplot illustrates the relationship between dentist supply rates and non-traumatic dental emergency department (ED) utilization across California counties. Dentist supply is represented on the horizontal axis, while emergency department visits per 100,000 population are displayed on the vertical axis.

The regression line demonstrates a weak negative relationship between dentist supply and emergency department utilization. This pattern is consistent with the previously calculated Pearson correlation coefficient of r = -0.197.

The visualization indicates that observations with higher dentist supply rates generally tend to have somewhat lower emergency department utilization. However, the considerable dispersion of observations around the regression line suggests that dentist availability alone does not adequately explain differences in dental emergency department visits.

Several observations also demonstrate exceptionally high emergency department utilization despite having moderate dentist supply rates. These outliers suggest that additional factors may influence emergency department utilization beyond the geographic availability of dental professionals.

Figure 4: Average Dental Emergency Department Visit Rates by California Region

The regional bar chart illustrates differences in average non-traumatic dental emergency department utilization across California's Office of Health Workforce Development regions.

The Northern region demonstrates the highest average emergency department utilization, approximately 383.34 visits per 100,000 population, followed by the Sierra region at 293.24.

In contrast, Orange County demonstrates the lowest average utilization, approximately 84.61 visits per 100,000 population.

The substantial differences among regions indicate that dental emergency department utilization is not distributed uniformly across California.

These geographic variations may reflect differences in dental workforce availability, geographic accessibility, socioeconomic conditions, and healthcare infrastructure. However, the visualization does not establish which factors explain the observed differences.

Figure 5: Residual Analysis for Linear Regression

The residual scatterplot evaluates the prediction errors produced by the Linear Regression model.

Residuals represent the difference between actual and predicted emergency department visit rates:

\text{Residual}=\text{Actual ED Rate}-\text{Predicted ED Rate}

The horizontal axis represents predicted emergency department visit rates, while the vertical axis represents residual values.

The red dashed horizontal line represents zero prediction error.

The visualization reveals that residuals are not distributed uniformly around zero. Although many observations have relatively small prediction errors, several demonstrate substantial positive residuals.

The largest positive residual exceeds approximately 1,200 visits per 100,000 population, indicating that the model substantially underestimated an exceptionally high observed emergency department visit rate.

The scatterplot also contains negative residuals, demonstrating that the model overestimated utilization for some observations.

These patterns indicate that the model does not consistently predict emergency department utilization across the full range of observed values.

Implications for Model Performance

The residual plot supports three important conclusions:

The model has difficulty predicting extreme observations. Exceptionally high utilization rates are substantially underestimated.

Prediction errors vary considerably. Some observations are predicted relatively accurately, while others have large errors.

The model may be missing important explanatory variables. Workforce availability and diagnosis categories alone may not adequately represent the factors influencing emergency department utilization.

These findings are consistent with the Linear Regression model's relatively modest predictive performance, particularly its R² of 0.151.

Figure 6: Distribution of Linear Regression Residuals

The residual distribution histogram provides additional information about the magnitude and distribution of prediction errors.

The horizontal axis represents residual values, while the vertical axis represents their frequency.

The red dashed vertical line represents zero prediction error.

The histogram reveals that most residuals are concentrated around relatively small negative values, indicating that the model frequently produces predictions slightly higher than observed emergency department visit rates.

However, the distribution also demonstrates a pronounced right-skewed pattern, with a small number of exceptionally large positive residuals.

These large positive residuals indicate that the model substantially underestimated emergency department utilization for certain observations.

The distribution is therefore not approximately symmetric around zero.

Statistical Interpretation

The right-skewed residual distribution suggests that extreme observations contribute substantially to overall prediction error.

This finding helps explain why the model's Root Mean Squared Error (RMSE) remains relatively high at 170.63 visits per 100,000 population.

Because RMSE gives greater weight to large prediction errors, unusually high positive residuals can substantially influence this metric.

The histogram also suggests that conventional assumptions about normally distributed errors may not hold. However, formal diagnostic testing would be needed to evaluate residual normality and other regression assumptions.

Importantly, these are cross-validated prediction residuals, so their distribution should not be treated as a complete formal assessment of the assumptions underlying an ordinary least squares model fitted to the entire dataset.


```python

```

## 9.3 Save Results


```python
# Save regression evaluation results

results_df.to_csv(
    "oral_health_workforce_predictions.csv",
    index=False
)

# Save actual and predicted values

prediction_results = df[
    ["county", "diag_group", "EDRate"]
].copy()

for model_name, values in predictions.items():

    column_name = (
        model_name.lower()
        .replace(" ", "_")
        + "_prediction"
    )

    prediction_results[column_name] = values

prediction_results.to_csv(
    "oral_health_workforce_predictions.csv",
    index=False
)

print("Model evaluation results saved successfully!")
print("Prediction results saved successfully!")
```

    Model evaluation results saved successfully!
    Prediction results saved successfully!
    

## 10.) Overall Discussion and Conclusion

The combined findings demonstrate that oral health workforce availability provides some information about non-traumatic dental emergency department utilization across California counties, but the relationships are relatively weak and the predictive performance of the models remains limited.

The dentist supply scatterplot identified a weak negative association between workforce availability and emergency department utilization, providing preliminary support for the hypothesis that counties with fewer dentists may experience higher rates of emergency dental care utilization.

The regional comparison demonstrated substantial geographic variation, with higher unweighted average utilization in the Northern and Sierra regions.

The residual analyses revealed additional limitations in the Linear Regression model, particularly its tendency to underestimate exceptionally high emergency department visit rates.

Although Linear Regression achieved the strongest predictive performance, its R² of 0.151 indicates that substantial variation remains unexplained by the selected workforce and diagnosis-related variables.

These findings suggest that workforce availability alone is insufficient to explain the complexity of emergency department utilization. Other factors, including socioeconomic conditions, insurance coverage, transportation barriers, and preventive dental care accessibility, may contribute to the observed patterns.

From a public health perspective, the results emphasize the importance of combining workforce assessments with broader community healthcare access indicators.


