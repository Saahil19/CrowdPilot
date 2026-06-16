import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata['kernelspec'] = {
    'display_name': 'Python (gridlock_venv)',
    'language': 'python',
    'name': 'gridlock_venv'
}
nb.metadata['language_info'] = {'name': 'python'}

cells = []

# ─── Cell 0: Title markdown ───
cells.append(nbf.v4.new_markdown_cell("""# 🚦 Gridlock Event — Step 1: Data Cleaning & Feature Engineering
**Dataset:** Astram Bengaluru Traffic Event Data (~8,200 records)

### Steps covered:
1. Load & inspect raw data
2. Parse datetime → hour, day-of-week, month, is_weekend
3. Compute event duration (minutes)
4. Encode `event_cause` (label + one-hot)
5. Derive composite severity score
6. Cluster junctions by incident frequency (hotspot zones)
7. Flag rush-hour events
8. Save cleaned dataset
"""))

# ─── Cell 1: Imports ───
cells.append(nbf.v4.new_code_cell("""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings, os

from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans

warnings.filterwarnings('ignore')
sns.set_theme(style='darkgrid', palette='muted')
plt.rcParams['figure.dpi'] = 110

print("✅ All imports successful")
"""))

# ─── Cell 2: Load data ───
cells.append(nbf.v4.new_markdown_cell("## 1️⃣ Load & Inspect Raw Data"))
cells.append(nbf.v4.new_code_cell("""\
CSV_PATH = r"Astram event data_anonymized - Astram event data_anonymizedb40ac87 (1).csv"

df = pd.read_csv(CSV_PATH, low_memory=False)
print(f"Shape: {df.shape}")
print(f"Columns ({len(df.columns)}):")
print(df.columns.tolist())
"""))

cells.append(nbf.v4.new_code_cell("""\
df.head(3)
"""))

cells.append(nbf.v4.new_code_cell("""\
# Basic info
print("\\n--- dtypes ---")
print(df.dtypes[['event_type','event_cause','requires_road_closure',
                  'start_datetime','end_datetime','status','priority',
                  'corridor','zone','junction','latitude','longitude',
                  'veh_type']])

print("\\n--- Null counts (selected cols) ---")
key_cols = ['event_cause','start_datetime','closed_datetime','priority',
            'requires_road_closure','corridor','veh_type','latitude','longitude']
print(df[key_cols].isnull().sum())
"""))

cells.append(nbf.v4.new_code_cell("""\
print("event_cause value counts:")
print(df['event_cause'].value_counts())
print("\\nevent_type:", df['event_type'].value_counts().to_dict())
print("priority:", df['priority'].value_counts().to_dict())
print("requires_road_closure:", df['requires_road_closure'].value_counts().to_dict())
"""))

# ─── Cell 3: Datetime parsing ───
cells.append(nbf.v4.new_markdown_cell("## 2️⃣ Parse Datetimes → Time Features"))
cells.append(nbf.v4.new_code_cell("""\
def parse_dt(col):
    \"\"\"Robust UTC-aware datetime parser.\"\"\"
    return pd.to_datetime(col, utc=True, errors='coerce')

df['start_dt']  = parse_dt(df['start_datetime'])
df['closed_dt'] = parse_dt(df['closed_datetime'])

# Extract time features from start_dt
df['hour']       = df['start_dt'].dt.hour
df['day_of_week']= df['start_dt'].dt.dayofweek   # 0=Mon, 6=Sun
df['day_name']   = df['start_dt'].dt.day_name()
df['month']      = df['start_dt'].dt.month
df['month_name'] = df['start_dt'].dt.month_name()
df['year']       = df['start_dt'].dt.year
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

print("✅ Datetime features extracted")
print(df[['start_dt','hour','day_of_week','day_name','month','is_weekend']].head(5))
"""))

cells.append(nbf.v4.new_code_cell("""\
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# Events by hour
df['hour'].value_counts().sort_index().plot(kind='bar', ax=axes[0],
    color='steelblue', edgecolor='white')
axes[0].set_title('Events by Hour of Day')
axes[0].set_xlabel('Hour')
axes[0].set_ylabel('Count')

# Events by day
day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
df['day_name'].value_counts().reindex(day_order).plot(kind='bar', ax=axes[1],
    color='coral', edgecolor='white')
axes[1].set_title('Events by Day of Week')
axes[1].set_xlabel('Day')

# Events by month
df['month_name'].value_counts().plot(kind='bar', ax=axes[2],
    color='mediumseagreen', edgecolor='white')
axes[2].set_title('Events by Month')
axes[2].set_xlabel('Month')

plt.tight_layout()
plt.savefig('plot_time_features.png', bbox_inches='tight')
plt.show()
print("✅ Time feature charts saved")
"""))

# ─── Cell 4: Duration ───
cells.append(nbf.v4.new_markdown_cell("## 3️⃣ Compute Event Duration (minutes)"))
cells.append(nbf.v4.new_code_cell("""\
df['duration_min'] = (df['closed_dt'] - df['start_dt']).dt.total_seconds() / 60

# Keep only plausible durations: 1 min to 48 hours
df['duration_min'] = df['duration_min'].where(
    df['duration_min'].between(1, 2880), np.nan
)

print(f"Duration computed for {df['duration_min'].notna().sum()} events")
print(df['duration_min'].describe().round(1))
"""))

cells.append(nbf.v4.new_code_cell("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Histogram of duration
df['duration_min'].dropna().plot(kind='hist', bins=50, ax=axes[0],
    color='steelblue', edgecolor='white')
axes[0].set_title('Event Duration Distribution')
axes[0].set_xlabel('Duration (minutes)')
axes[0].set_ylabel('Count')

# Median duration by cause
dur_by_cause = (df.groupby('event_cause')['duration_min']
                  .median()
                  .sort_values(ascending=False))
dur_by_cause.plot(kind='barh', ax=axes[1], color='darkorange', edgecolor='white')
axes[1].set_title('Median Duration by Event Cause')
axes[1].set_xlabel('Minutes')

plt.tight_layout()
plt.savefig('plot_duration.png', bbox_inches='tight')
plt.show()
"""))

# ─── Cell 5: Encode event_cause ───
cells.append(nbf.v4.new_markdown_cell("## 4️⃣ Encode `event_cause` — Label + One-Hot"))
cells.append(nbf.v4.new_code_cell("""\
# Fill missing event_cause
df['event_cause'] = df['event_cause'].fillna('unknown').str.strip().str.lower()

# Label encoding
le = LabelEncoder()
df['event_cause_label'] = le.fit_transform(df['event_cause'])
cause_map = dict(zip(le.classes_, le.transform(le.classes_)))
print("Label encoding map:", cause_map)

# One-hot encoding (prefix=cause)
ohe_df = pd.get_dummies(df['event_cause'], prefix='cause')
df = pd.concat([df, ohe_df], axis=1)

ohe_cols = [c for c in df.columns if c.startswith('cause_')]
print(f"\\n✅ One-hot columns added ({len(ohe_cols)}):", ohe_cols)
"""))

# ─── Cell 6: Severity score ───
cells.append(nbf.v4.new_markdown_cell("## 5️⃣ Derive Composite Severity Score"))
cells.append(nbf.v4.new_code_cell("""\
# --- Component 1: priority (High=2, Low=1, missing=0)
df['priority_clean'] = df['priority'].str.strip().str.title()
priority_map = {'High': 2, 'Low': 1}
df['priority_score'] = df['priority_clean'].map(priority_map).fillna(0).astype(int)

# --- Component 2: requires_road_closure (True/False/'TRUE'/'FALSE')
def parse_bool(val):
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, str):
        return 1 if val.strip().upper() == 'TRUE' else 0
    return 0

df['road_closure_score'] = df['requires_road_closure'].apply(parse_bool)

# --- Component 3: event_type (planned=1, unplanned=2)
event_type_map = {'planned': 1, 'unplanned': 2}
df['event_type_score'] = df['event_type'].str.strip().str.lower().map(event_type_map).fillna(0).astype(int)

# --- Component 4: vehicle type severity
veh_severity = {
    'heavy_vehicle': 3, 'truck': 3, 'ksrtc_bus': 3,
    'private_bus': 2,  'bmtc_bus': 2,
    'lcv': 1, 'private_car': 1, 'auto': 1, 'others': 1
}
df['veh_type_clean'] = df['veh_type'].str.strip().str.lower().fillna('unknown')
df['veh_type_score'] = df['veh_type_clean'].map(veh_severity).fillna(0).astype(int)

# --- Composite: weighted sum
df['severity_score'] = (
    df['priority_score']      * 2.0 +   # most important
    df['road_closure_score']  * 2.5 +   # road blocked = critical
    df['event_type_score']    * 1.0 +
    df['veh_type_score']      * 1.5
)

# Normalise to 0–10
max_possible = 2*2.0 + 1*2.5 + 2*1.0 + 3*1.5  # = 4+2.5+2+4.5 = 13
df['severity_score_norm'] = (df['severity_score'] / max_possible * 10).round(2)

print("✅ Severity score computed")
print(df['severity_score_norm'].describe().round(2))
"""))

cells.append(nbf.v4.new_code_cell("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

df['severity_score_norm'].plot(kind='hist', bins=30, ax=axes[0],
    color='crimson', edgecolor='white')
axes[0].set_title('Normalised Severity Score Distribution (0–10)')
axes[0].set_xlabel('Severity Score')

# Mean severity by event_cause
sev_by_cause = (df.groupby('event_cause')['severity_score_norm']
                  .mean()
                  .sort_values(ascending=False))
sev_by_cause.plot(kind='barh', ax=axes[1], color='tomato', edgecolor='white')
axes[1].set_title('Mean Severity Score by Event Cause')
axes[1].set_xlabel('Severity Score (0–10)')

plt.tight_layout()
plt.savefig('plot_severity.png', bbox_inches='tight')
plt.show()
"""))

# ─── Cell 7: Rush hour ───
cells.append(nbf.v4.new_markdown_cell("## 6️⃣ Flag Rush-Hour Events"))
cells.append(nbf.v4.new_code_cell("""\
def is_rush_hour(hour):
    \"\"\"Morning 7-10 AM or Evening 5-9 PM\"\"\"
    return int((7 <= hour <= 10) or (17 <= hour <= 21))

df['is_rush_hour'] = df['hour'].apply(is_rush_hour)

print("Rush hour distribution:")
print(df['is_rush_hour'].value_counts().rename({0:'Off-peak', 1:'Rush Hour'}))
print(f"\\nRush hour % = {df['is_rush_hour'].mean()*100:.1f}%")
"""))

cells.append(nbf.v4.new_code_cell("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Events by hour coloured by rush-hour
hour_counts = df.groupby(['hour', 'is_rush_hour']).size().unstack(fill_value=0)
hour_counts.columns = ['Off-Peak', 'Rush Hour']
hour_counts.plot(kind='bar', stacked=True, ax=axes[0],
    color=['steelblue','darkorange'], edgecolor='white')
axes[0].set_title('Events by Hour (Rush vs Off-Peak)')
axes[0].set_xlabel('Hour of Day')

# Severity comparison
df.groupby('is_rush_hour')['severity_score_norm'].mean().plot(
    kind='bar', ax=axes[1], color=['steelblue','darkorange'], edgecolor='white')
axes[1].set_title('Avg Severity: Rush vs Off-Peak')
axes[1].set_xticklabels(['Off-Peak', 'Rush Hour'], rotation=0)
axes[1].set_ylabel('Mean Severity Score')

plt.tight_layout()
plt.savefig('plot_rush_hour.png', bbox_inches='tight')
plt.show()
"""))

# ─── Cell 8: Hotspot clustering ───
cells.append(nbf.v4.new_markdown_cell("## 7️⃣ Hotspot Clustering (KMeans on lat/lon)"))
cells.append(nbf.v4.new_code_cell("""\
# Filter valid lat/lon
geo = df[(df['latitude'].notna()) &
         (df['longitude'].notna()) &
         (df['latitude'] != 0) &
         (df['longitude'] != 0) &
         (df['latitude'].between(12.5, 13.5)) &
         (df['longitude'].between(77.3, 77.9))].copy()

print(f"Valid geo records: {len(geo)}")

coords = geo[['latitude', 'longitude']].values

# Elbow method to find optimal K
inertias = []
K_range = range(3, 16)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init='auto')
    km.fit(coords)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(list(K_range), inertias, 'o-', color='steelblue')
plt.title('Elbow Method — Optimal K for Hotspot Clustering')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.xticks(list(K_range))
plt.savefig('plot_elbow.png', bbox_inches='tight')
plt.show()
print("✅ Inspect the elbow — pick K where curve bends sharply")
"""))

cells.append(nbf.v4.new_code_cell("""\
# Fit with chosen K (adjust if needed based on elbow)
K = 8

km_final = KMeans(n_clusters=K, random_state=42, n_init='auto')
geo['hotspot_zone'] = km_final.fit_predict(geo[['latitude', 'longitude']].values)

# Map clusters back to original df
df['hotspot_zone'] = np.nan
df.loc[geo.index, 'hotspot_zone'] = geo['hotspot_zone'].values
df['hotspot_zone'] = df['hotspot_zone'].astype('Int64')  # nullable int

# Cluster centre labels
centers = pd.DataFrame(km_final.cluster_centers_, columns=['lat_c', 'lon_c'])
centers.index.name = 'hotspot_zone'
print("Cluster centres:")
print(centers.round(4))
"""))

cells.append(nbf.v4.new_code_cell("""\
# Incident count per hotspot
hotspot_counts = geo.groupby('hotspot_zone').size().rename('incident_count').reset_index()
hotspot_counts = hotspot_counts.merge(centers.reset_index(), on='hotspot_zone')
hotspot_counts = hotspot_counts.sort_values('incident_count', ascending=False)
print("\\nHotspot incident counts:")
print(hotspot_counts.to_string(index=False))
"""))

cells.append(nbf.v4.new_code_cell("""\
fig, ax = plt.subplots(figsize=(10, 8))

scatter = ax.scatter(
    geo['longitude'], geo['latitude'],
    c=geo['hotspot_zone'], cmap='tab10', alpha=0.5, s=10, linewidths=0
)
ax.scatter(
    centers['lon_c'], centers['lat_c'],
    c='black', s=150, marker='X', zorder=5, label='Cluster Centres'
)

# Label each centre
for _, row in hotspot_counts.iterrows():
    ax.annotate(
        f"Z{int(row.hotspot_zone)}\\n({row.incident_count})",
        (row.lon_c, row.lat_c),
        textcoords='offset points', xytext=(6, 4), fontsize=8, fontweight='bold'
    )

plt.colorbar(scatter, ax=ax, label='Hotspot Zone')
ax.set_title(f'Traffic Incident Hotspot Zones (K={K}) — Bengaluru', fontsize=13)
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.legend()
plt.tight_layout()
plt.savefig('plot_hotspot_map.png', bbox_inches='tight', dpi=120)
plt.show()
print("✅ Hotspot map saved")
"""))

# ─── Cell 9: Folium interactive map ───
cells.append(nbf.v4.new_markdown_cell("## 🗺️ Interactive Hotspot Map (Folium)"))
cells.append(nbf.v4.new_code_cell("""\
import folium
from folium.plugins import HeatMap

# Re-filter geo in case kernel state differs
_geo = df[
    df['latitude'].notna() & df['longitude'].notna() &
    (df['latitude'] != 0) & (df['longitude'] != 0) &
    df['latitude'].between(12.5, 13.5) &
    df['longitude'].between(77.3, 77.9)
].copy()

# Bengaluru centre
m = folium.Map(location=[12.97, 77.59], zoom_start=12, tiles='CartoDB positron')

# Heatmap layer
heat_data = _geo[['latitude', 'longitude']].dropna().values.tolist()
HeatMap(heat_data, radius=10, blur=12, max_zoom=14).add_to(m)

# Cluster centre markers
COLORS = ['red','blue','green','purple','orange',
          'darkred','darkblue','darkgreen','cadetblue','pink']

for _, row in hotspot_counts.iterrows():
    folium.CircleMarker(
        location=[row.lat_c, row.lon_c],
        radius=12,
        color=COLORS[int(row.hotspot_zone) % len(COLORS)],
        fill=True, fill_opacity=0.85,
        popup=folium.Popup(
            f\"<b>Zone {int(row.hotspot_zone)}</b><br>Incidents: {row.incident_count}\", max_width=200
        ),
        tooltip=f\"Zone {int(row.hotspot_zone)} | {row.incident_count} incidents\"
    ).add_to(m)

m.save('hotspot_map.html')
print('Interactive map saved: hotspot_map.html')
m
"""))

# ─── Cell 10: Final cleaned dataset ───
cells.append(nbf.v4.new_markdown_cell("## 8️⃣ Final Feature Summary & Save"))
cells.append(nbf.v4.new_code_cell("""\
# All engineered columns
engineered_cols = [
    'id', 'event_type', 'event_cause', 'event_cause_label',
    'requires_road_closure', 'road_closure_score',
    'priority', 'priority_score',
    'start_dt', 'closed_dt',
    'hour', 'day_of_week', 'day_name', 'month', 'month_name', 'year', 'is_weekend',
    'duration_min',
    'veh_type', 'veh_type_score',
    'event_type_score',
    'severity_score', 'severity_score_norm',
    'is_rush_hour',
    'latitude', 'longitude', 'hotspot_zone',
    'corridor', 'zone', 'junction', 'police_station', 'status'
] + ohe_cols

# Keep only cols that exist
final_cols = [c for c in engineered_cols if c in df.columns]
df_clean = df[final_cols].copy()

print(f"✅ Cleaned dataset shape: {df_clean.shape}")
print("\\nSample engineered row:")
df_clean.head(3)
"""))

cells.append(nbf.v4.new_code_cell("""\
OUT_PATH = 'gridlock_features.csv'
df_clean.to_csv(OUT_PATH, index=False)
print(f"✅ Saved → {OUT_PATH}")

print("\\n=== FEATURE ENGINEERING SUMMARY ===")
print(f"  Total records        : {len(df_clean)}")
print(f"  Datetime features    : hour, day_of_week, month, is_weekend, year")
print(f"  Duration computed    : {df_clean['duration_min'].notna().sum()} events")
print(f"  Event cause labels   : {df_clean['event_cause_label'].nunique()} unique causes")
print(f"  One-hot cols         : {len(ohe_cols)}")
print(f"  Severity score range : {df_clean['severity_score_norm'].min():.1f} – {df_clean['severity_score_norm'].max():.1f}")
print(f"  Rush-hour events     : {df_clean['is_rush_hour'].sum()} ({df_clean['is_rush_hour'].mean()*100:.1f}%)")
print(f"  Hotspot zones        : {K}")
print(f"  Geo-tagged records   : {df_clean['hotspot_zone'].notna().sum()}")
"""))

cells.append(nbf.v4.new_markdown_cell("""\
## ✅ All Steps Complete

| Feature | Description |
|---|---|
| `hour`, `day_of_week`, `month`, `is_weekend` | Temporal context from `start_datetime` |
| `duration_min` | Event resolution time in minutes |
| `event_cause_label` | Label-encoded cause (for tree models) |
| `cause_*` columns | One-hot encoded cause (for linear models) |
| `severity_score_norm` | Weighted score 0–10 from priority + closure + veh_type + event_type |
| `is_rush_hour` | 1 if event occurs 7–10 AM or 5–9 PM |
| `hotspot_zone` | KMeans cluster ID (0–7) by geographic location |

**Next step → Step 2: Hotspot Analysis & Pattern Visualization**
"""))

nb.cells = cells

# Write notebook
out_path = r"c:\Users\Saahil Saitwal\OneDrive\Desktop\Grdilock_Event\01_data_cleaning_feature_engineering.ipynb"
with open(out_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"✅ Notebook written → {out_path}")
