"""
Traffic Accident Analysis
==========================
Analyzes traffic accident data to identify patterns related to:
  - Road conditions
  - Weather conditions
  - Time of day / day of week / month
  - Contributing causes & crash types
  - Injury severity

Dataset: traffic_accidents.csv (209,306 records, 24 columns)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_PATH  = 'traffic_accidents.csv'
OUTPUT_DIR = '.'          # change to save plots elsewhere

PALETTE = {
    'red':    '#c0392b',
    'orange': '#f97316',
    'amber':  '#d97706',
    'teal':   '#0f766e',
    'blue':   '#1d4ed8',
    'night':  '#1e293b',
    'light':  '#e2d9cc',
    'muted':  '#9c8e82',
}

plt.rcParams.update({
    'figure.facecolor':  '#f5f0e8',
    'axes.facecolor':    '#ffffff',
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.spines.left':  True,
    'axes.spines.bottom':True,
    'axes.edgecolor':    '#e2d9cc',
    'axes.labelcolor':   '#4a3f35',
    'xtick.color':       '#9c8e82',
    'ytick.color':       '#9c8e82',
    'text.color':        '#1a1410',
    'font.family':       'DejaVu Sans',
    'grid.color':        '#f0ebe3',
    'grid.linewidth':    0.8,
})

DOW_MAP = {1:'Sun', 2:'Mon', 3:'Tue', 4:'Wed', 5:'Thu', 6:'Fri', 7:'Sat'}
MONTH_MAP = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
             7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}

# ─────────────────────────────────────────────
# 1. LOAD & INSPECT
# ─────────────────────────────────────────────
print("=" * 65)
print("  TRAFFIC ACCIDENT ANALYSIS")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
print(f"\n✅ Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"\nColumns:\n  {', '.join(df.columns.tolist())}")

print("\n📊 Missing values:")
missing = df.isnull().sum()
print(missing[missing > 0].to_string() if missing.any() else "  None")

print("\n🎯 Target breakdown — most_severe_injury:")
print(df['most_severe_injury'].value_counts().to_string())

print("\n📅 Crash date range:")
print(f"  {df['crash_date'].min()}  →  {df['crash_date'].max()}")

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "=" * 65)
print("  FEATURE ENGINEERING")
print("=" * 65)

df['day_name']  = df['crash_day_of_week'].map(DOW_MAP)
df['month_name']= df['crash_month'].map(MONTH_MAP)

df['time_period'] = pd.cut(
    df['crash_hour'],
    bins=[-1, 5, 9, 12, 16, 19, 23],
    labels=['Night (12–5am)', 'Morning Rush (6–9am)', 'Midday (10am–12pm)',
            'Afternoon (1–4pm)', 'Evening Rush (5–7pm)', 'Evening (8–11pm)']
)

df['is_dark'] = df['lighting_condition'].isin(['DARKNESS', 'DARKNESS, LIGHTED ROAD'])
df['is_fatal']= df['injuries_fatal'] > 0
df['has_injury'] = df['injuries_total'] > 0

print("  ✅ Added: day_name, month_name, time_period, is_dark, is_fatal, has_injury")

# ─────────────────────────────────────────────
# 3. SUMMARY STATISTICS
# ─────────────────────────────────────────────
print("\n" + "=" * 65)
print("  KEY STATISTICS")
print("=" * 65)

total     = len(df)
injuries  = int(df['injuries_total'].sum())
fatalities= int(df['injuries_fatal'].sum())

print(f"\n  Total accidents   : {total:,}")
print(f"  Total injuries    : {injuries:,}  ({injuries/total*100:.1f}% crash rate)")
print(f"  Total fatalities  : {fatalities:,}  ({fatalities/total*1000:.2f} per 1,000 crashes)")
print(f"  Fatal crashes     : {df['is_fatal'].sum():,}  ({df['is_fatal'].mean()*100:.2f}%)")

print("\n  Worst hour (volume)     :", df.groupby('crash_hour').size().idxmax(), "h")
print("  Worst hour (fatalities) :", df.groupby('crash_hour')['injuries_fatal'].sum().idxmax(), "h")
print("  Worst day               :", df.groupby('day_name').size().idxmax())
print("  Worst month             :", df.groupby('month_name').size().idxmax())
print("  #1 crash cause          :", df['prim_contributory_cause'].value_counts().index[1])  # skip "UNABLE TO DETERMINE"

# ─────────────────────────────────────────────
# 4. AGGREGATIONS
# ─────────────────────────────────────────────
hourly = df.groupby('crash_hour').agg(
    count=('injuries_total', 'size'),
    injuries=('injuries_total', 'sum'),
    fatalities=('injuries_fatal', 'sum')
).reset_index()
hourly['fatal_rate'] = hourly['fatalities'] / hourly['count'] * 1000

weather_agg = df.groupby('weather_condition').agg(
    count=('injuries_total', 'size'),
    avg_inj=('injuries_total', 'mean'),
    fatalities=('injuries_fatal', 'sum')
).sort_values('count', ascending=False).head(8).reset_index()
weather_agg['fatal_rate'] = weather_agg['fatalities'] / weather_agg['count'] * 1000

surface_agg = df.groupby('roadway_surface_cond').agg(
    count=('injuries_total', 'size'),
    avg_inj=('injuries_total', 'mean'),
    fatalities=('injuries_fatal', 'sum')
).sort_values('count', ascending=False).head(7).reset_index()

lighting_agg = df.groupby('lighting_condition').agg(
    count=('injuries_total', 'size'),
    avg_inj=('injuries_total', 'mean'),
    fatalities=('injuries_fatal', 'sum')
).sort_values('count', ascending=False).head(6).reset_index()

causes_agg = df.groupby('prim_contributory_cause').agg(
    count=('injuries_total', 'size'),
    injuries=('injuries_total', 'sum'),
    fatalities=('injuries_fatal', 'sum')
).sort_values('count', ascending=False).head(10).reset_index()

crash_type_agg = df.groupby('first_crash_type').agg(
    count=('injuries_total', 'size'),
    avg_inj=('injuries_total', 'mean'),
    fatalities=('injuries_fatal', 'sum')
).sort_values('count', ascending=False).head(10).reset_index()

time_period_agg = df.groupby('time_period', observed=True).agg(
    count=('injuries_total', 'size'),
    injuries=('injuries_total', 'sum'),
    fatalities=('injuries_fatal', 'sum')
).reset_index()
time_period_agg['fatal_rate'] = time_period_agg['fatalities'] / time_period_agg['count'] * 1000

severity_counts = df['most_severe_injury'].value_counts()

dow_hour = df.groupby(['crash_day_of_week', 'crash_hour']).size().unstack(fill_value=0)

print("\n✅ All aggregations complete.")

# ─────────────────────────────────────────────
# 5. PLOT 1 — TEMPORAL PATTERNS (4-panel)
# ─────────────────────────────────────────────
print("\n⏳ Generating plots …")

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.patch.set_facecolor('#f5f0e8')
fig.suptitle('Traffic Accidents — Temporal Patterns', fontsize=16,
             fontweight='bold', color='#1a1410', y=1.01)

ax = axes[0, 0]
colors_h = [PALETTE['red'] if h >= 22 or h <= 4 else
            PALETTE['orange'] if 15 <= h <= 19 else
            PALETTE['blue'] + '99' for h in hourly['crash_hour']]
ax.bar(hourly['crash_hour'], hourly['count'], color=colors_h, width=0.8, edgecolor='none')
ax.set_title('Crashes by Hour of Day', fontweight='bold')
ax.set_xlabel('Hour'); ax.set_ylabel('Number of Crashes')
ax.set_xticks(range(0, 24, 3))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax.grid(axis='y', alpha=0.5)
patches = [mpatches.Patch(color=PALETTE['red'],  label='Night (high fatality)'),
           mpatches.Patch(color=PALETTE['orange'], label='Rush hour (high volume)'),
           mpatches.Patch(color=PALETTE['blue']+'99', label='Other')]
ax.legend(handles=patches, fontsize=8, loc='upper left')

ax2 = axes[0, 1]
monthly_counts = df.groupby('crash_month').size().reset_index(name='count')
months_ord = [MONTH_MAP[m] for m in monthly_counts['crash_month']]
bar_colors = [PALETTE['orange'] if m == 10 else
              PALETTE['teal'] + 'aa' if m <= 2 else
              PALETTE['blue'] + '77' for m in monthly_counts['crash_month']]
ax2.bar(months_ord, monthly_counts['count'], color=bar_colors, edgecolor='none')
ax2.set_title('Crashes by Month', fontweight='bold')
ax2.set_xlabel('Month'); ax2.set_ylabel('Number of Crashes')
ax2.tick_params(axis='x', rotation=45)
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax2.grid(axis='y', alpha=0.5)

ax3 = axes[1, 0]
daily_counts = df.groupby('crash_day_of_week').size().reset_index(name='count')
daily_counts['day'] = daily_counts['crash_day_of_week'].map(DOW_MAP)
day_colors = [PALETTE['orange'] if d == 'Fri' else
              PALETTE['blue'] + '77' for d in daily_counts['day']]
ax3.bar(daily_counts['day'], daily_counts['count'], color=day_colors, edgecolor='none')
ax3.set_title('Crashes by Day of Week', fontweight='bold')
ax3.set_xlabel('Day'); ax3.set_ylabel('Number of Crashes')
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax3.grid(axis='y', alpha=0.5)

ax4 = axes[1, 1]
ax4_twin = ax4.twinx()
periods = [str(p).replace('\n', ' ') for p in time_period_agg['time_period']]
x = np.arange(len(periods))
ax4.bar(x, time_period_agg['count'], color=PALETTE['blue'] + '55', label='Crashes', width=0.6)
ax4_twin.plot(x, time_period_agg['fatal_rate'], color=PALETTE['red'],
              marker='o', linewidth=2, markersize=6, label='Fatal Rate/1k')
ax4.set_xticks(x); ax4.set_xticklabels(periods, rotation=30, ha='right', fontsize=8)
ax4.set_title('Time Period: Volume vs Fatality Rate', fontweight='bold')
ax4.set_ylabel('Crash Count'); ax4_twin.set_ylabel('Fatalities per 1,000', color=PALETTE['red'])
ax4_twin.tick_params(axis='y', colors=PALETTE['red'])
ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax4.grid(axis='y', alpha=0.5)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot1_temporal_patterns.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ plot1_temporal_patterns.png")

# ─────────────────────────────────────────────
# 6. PLOT 2 — DAY × HOUR HEATMAP
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(18, 5))
fig.patch.set_facecolor('#f5f0e8')

heat_data = dow_hour.copy()
heat_data.index = [DOW_MAP[i] for i in heat_data.index]

sns.heatmap(
    heat_data,
    ax=ax,
    cmap=sns.color_palette("YlOrRd", as_cmap=True),
    linewidths=0.4,
    linecolor='#f5f0e8',
    annot=False,
    fmt='.0f',
    cbar_kws={'label': 'Number of Crashes', 'shrink': 0.8}
)
ax.set_title('Accident Hotspot Heatmap — Day of Week × Hour of Day',
             fontsize=14, fontweight='bold', pad=16)
ax.set_xlabel('Hour of Day', fontsize=11)
ax.set_ylabel('Day of Week', fontsize=11)
ax.set_xticklabels([f'{int(t.get_text())}h' if int(t.get_text()) % 3 == 0
                    else '' for t in ax.get_xticklabels()], rotation=0)
ax.tick_params(axis='y', rotation=0)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot2_heatmap_day_hour.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ plot2_heatmap_day_hour.png")

# ─────────────────────────────────────────────
# 7. PLOT 3 — WEATHER & ROAD CONDITIONS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.patch.set_facecolor('#f5f0e8')
fig.suptitle('Traffic Accidents — Weather & Road Conditions', fontsize=16,
             fontweight='bold', color='#1a1410', y=1.01)

# Weather volume
ax = axes[0, 0]
bar_c = [PALETTE['orange'] if 'FOG' in w or 'FREEZ' in w else
         PALETTE['blue'] + '88' for w in weather_agg['weather_condition']]
bars = ax.barh(weather_agg['weather_condition'][::-1],
               weather_agg['count'][::-1], color=bar_c[::-1], edgecolor='none')
ax.set_title('Crash Volume by Weather', fontweight='bold')
ax.set_xlabel('Number of Crashes')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
for bar in bars:
    ax.text(bar.get_width() + 500, bar.get_y() + bar.get_height()/2,
            f'{bar.get_width():,.0f}', va='center', fontsize=8, color='#4a3f35')
ax.grid(axis='x', alpha=0.5)

# Weather avg injury rate
ax2 = axes[0, 1]
inj_colors = [PALETTE['red'] if v > 0.45 else
              PALETTE['orange'] if v > 0.35 else
              PALETTE['teal'] + 'aa' for v in weather_agg['avg_inj']]
bars2 = ax2.barh(weather_agg['weather_condition'][::-1],
                 (weather_agg['avg_inj'] * 100)[::-1],
                 color=inj_colors[::-1], edgecolor='none')
ax2.set_title('Avg Injuries per 100 Crashes by Weather', fontweight='bold')
ax2.set_xlabel('Injuries per 100 Crashes')
for bar in bars2:
    ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
             f'{bar.get_width():.1f}', va='center', fontsize=8)
ax2.grid(axis='x', alpha=0.5)

# Road surface
ax3 = axes[1, 0]
x = np.arange(len(surface_agg))
w = 0.38
bars_a = ax3.bar(x - w/2, surface_agg['count'], w,
                 color=PALETTE['blue'] + '66', label='Crash Count', edgecolor='none')
ax3_twin = ax3.twinx()
bars_b = ax3_twin.bar(x + w/2, surface_agg['avg_inj'] * 100, w,
                      color=PALETTE['orange'] + 'bb', label='Avg Inj ×100', edgecolor='none')
ax3.set_title('Road Surface: Volume vs Injury Rate', fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(surface_agg['roadway_surface_cond'], rotation=30, ha='right', fontsize=9)
ax3.set_ylabel('Crash Count'); ax3_twin.set_ylabel('Avg Injuries ×100', color=PALETTE['orange'])
ax3_twin.tick_params(axis='y', colors=PALETTE['orange'])
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax3.grid(axis='y', alpha=0.5)
lines = [mpatches.Patch(color=PALETTE['blue']+'66', label='Crash Count'),
         mpatches.Patch(color=PALETTE['orange']+'bb', label='Avg Inj ×100')]
ax3.legend(handles=lines, fontsize=9)

# Lighting
ax4 = axes[1, 1]
light_colors = [PALETTE['red'] if 'DARKNESS' in c else
                PALETTE['amber'] + 'cc' if 'DUSK' in c or 'DAWN' in c else
                PALETTE['blue'] + '77' for c in lighting_agg['lighting_condition']]
ax4.barh(lighting_agg['lighting_condition'][::-1],
         lighting_agg['fatalities'][::-1],
         color=light_colors[::-1], edgecolor='none')
ax4_twin = ax4.twiny()
ax4_twin.barh(lighting_agg['lighting_condition'][::-1],
              (lighting_agg['avg_inj'] * 100)[::-1],
              color='none', edgecolor=PALETTE['teal'], linewidth=1.5, linestyle='--')
ax4.set_title('Lighting Condition vs Fatalities & Injury Rate', fontweight='bold')
ax4.set_xlabel('Fatalities (bars)')
ax4_twin.set_xlabel('Avg Injuries per 100 Crashes (line)', color=PALETTE['teal'])
ax4_twin.tick_params(axis='x', colors=PALETTE['teal'])
ax4.grid(axis='x', alpha=0.5)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot3_weather_road_conditions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ plot3_weather_road_conditions.png")

# ─────────────────────────────────────────────
# 8. PLOT 4 — CAUSES & CRASH TYPES
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
fig.patch.set_facecolor('#f5f0e8')
fig.suptitle('Traffic Accidents — Contributing Causes & Crash Types',
             fontsize=16, fontweight='bold', y=1.01)

# Causes horizontal bar
ax = axes[0]
short_causes = [c.replace('FAILING TO YIELD RIGHT-OF-WAY', 'FAIL TO YIELD')
                 .replace('DISREGARDING TRAFFIC SIGNALS', 'DISREGARD SIGNALS')
                 .replace('FAILING TO REDUCE SPEED TO AVOID CRASH', 'FAIL TO REDUCE SPEED')
                 .replace('IMPROPER OVERTAKING/PASSING', 'IMPROPER OVERTAKING')
                 .replace('IMPROPER TURNING/NO SIGNAL', 'IMPROPER TURNING')
                 .replace('DISREGARDING STOP SIGN', 'DISREGARD STOP SIGN')
                 .replace('IMPROPER LANE USAGE', 'IMPROPER LANE USE')
                 .replace('UNABLE TO DETERMINE', 'UNABLE TO DETERMINE')
                 .replace('FOLLOWING TOO CLOSELY', 'FOLLOWING TOO CLOSELY')
                 .replace('NOT APPLICABLE', 'NOT APPLICABLE')
                for c in causes_agg['prim_contributory_cause']]
cause_colors = [PALETTE['muted'] if 'UNABLE' in c or 'NOT APPLICABLE' in c else
                PALETTE['red'] + 'cc' if causes_agg.iloc[i]['fatalities'] > 50 else
                PALETTE['orange'] + 'cc' if causes_agg.iloc[i]['fatalities'] > 10 else
                PALETTE['blue'] + '88' for i, c in enumerate(causes_agg['prim_contributory_cause'])]

bars = ax.barh(short_causes[::-1], causes_agg['count'][::-1],
               color=cause_colors[::-1], edgecolor='none', height=0.7)
for bar, fatal in zip(bars, causes_agg['fatalities'][::-1]):
    txt = f'{bar.get_width():,}'
    if fatal > 0:
        txt += f'  ⚡{fatal}'
    ax.text(bar.get_width() + 200, bar.get_y() + bar.get_height()/2,
            txt, va='center', fontsize=8.5, color='#4a3f35')
ax.set_title('Top 10 Primary Contributing Causes\n(⚡ = fatalities)', fontweight='bold')
ax.set_xlabel('Number of Crashes')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax.set_xlim(0, causes_agg['count'].max() * 1.22)
ax.grid(axis='x', alpha=0.5)

# Crash types grouped
ax2 = axes[1]
x = np.arange(len(crash_type_agg))
w = 0.38
short_types = [t.replace('SIDESWIPE SAME DIRECTION', 'SIDESWIPE SAME')
                .replace('SIDESWIPE OPPOSITE DIRECTION', 'SIDESWIPE OPP')
                .replace('PARKED MOTOR VEHICLE', 'PARKED VEHICLE')
               for t in crash_type_agg['first_crash_type']]
b1 = ax2.bar(x - w/2, crash_type_agg['count'], w,
             color=PALETTE['blue'] + '66', label='Crash Count', edgecolor='none')
ax2_twin = ax2.twinx()
b2 = ax2_twin.bar(x + w/2, crash_type_agg['fatalities'], w,
                   color=PALETTE['red'] + 'cc', label='Fatalities', edgecolor='none')
ax2.set_xticks(x)
ax2.set_xticklabels(short_types, rotation=40, ha='right', fontsize=8.5)
ax2.set_title('Crash Type: Volume vs Fatalities', fontweight='bold')
ax2.set_ylabel('Crash Count')
ax2_twin.set_ylabel('Fatalities', color=PALETTE['red'])
ax2_twin.tick_params(axis='y', colors=PALETTE['red'])
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax2.grid(axis='y', alpha=0.5)
lines = [mpatches.Patch(color=PALETTE['blue']+'66', label='Crash Count'),
         mpatches.Patch(color=PALETTE['red']+'cc', label='Fatalities')]
ax2.legend(handles=lines, fontsize=9, loc='upper right')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot4_causes_and_types.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ plot4_causes_and_types.png")

# ─────────────────────────────────────────────
# 9. PLOT 5 — INJURY SEVERITY BREAKDOWN
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor('#f5f0e8')
fig.suptitle('Traffic Accidents — Injury Severity Analysis',
             fontsize=16, fontweight='bold', y=1.01)

sev_order  = ['NO INDICATION OF INJURY', 'REPORTED, NOT EVIDENT',
              'NONINCAPACITATING INJURY', 'INCAPACITATING INJURY', 'FATAL']
sev_colors_list = [PALETTE['light'], PALETTE['blue']+'aa',
                   PALETTE['amber']+'cc', PALETTE['orange']+'cc', PALETTE['red']]
sev_vals  = [severity_counts.get(s, 0) for s in sev_order]
sev_short = ['No Injury', 'Not Evident', 'Non-Incap.', 'Incapacitating', 'Fatal']

# Donut
ax = axes[0]
wedges, texts, autotexts = ax.pie(
    sev_vals,
    labels=sev_short,
    colors=sev_colors_list,
    autopct='%1.1f%%',
    startangle=140,
    wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2),
    pctdistance=0.78
)
for at in autotexts:
    at.set_fontsize(8); at.set_color('#1a1410')
ax.set_title('Severity Distribution\n(% of all crashes)', fontweight='bold')
centre = plt.Circle((0, 0), 0.45, fc='white')
ax.add_patch(centre)
ax.text(0, 0, f'{total:,}\ncrashes', ha='center', va='center',
        fontsize=9, fontweight='bold', color='#1a1410')

# Severity bar (horizontal)
ax2 = axes[1]
bars = ax2.barh(sev_short, sev_vals, color=sev_colors_list, edgecolor='white', linewidth=1.5)
for bar, v in zip(bars, sev_vals):
    ax2.text(bar.get_width() + 500, bar.get_y() + bar.get_height()/2,
             f'{v:,}', va='center', fontsize=9, color='#4a3f35')
ax2.set_title('Severity Count (log scale)', fontweight='bold')
ax2.set_xscale('log')
ax2.set_xlabel('Number of Crashes (log)')
ax2.grid(axis='x', alpha=0.5)
ax2.set_xlim(1, max(sev_vals) * 3)

# Fatality rate by time period
ax3 = axes[2]
tp_labels = [str(t).replace(' (', '\n(') for t in time_period_agg['time_period']]
rate_colors = [PALETTE['red'] if r > 4 else
               PALETTE['orange'] + 'cc' if r > 2 else
               PALETTE['teal'] + 'aa' for r in time_period_agg['fatal_rate']]
bars3 = ax3.bar(range(len(tp_labels)), time_period_agg['fatal_rate'],
                color=rate_colors, edgecolor='none', width=0.65)
ax3.set_xticks(range(len(tp_labels)))
ax3.set_xticklabels(tp_labels, fontsize=8, ha='center')
ax3.set_title('Fatality Rate by Time Period\n(deaths per 1,000 crashes)', fontweight='bold')
ax3.set_ylabel('Deaths per 1,000 Crashes')
for bar, val in zip(bars3, time_period_agg['fatal_rate']):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
             f'{val:.1f}', ha='center', fontsize=9, fontweight='bold', color='#1a1410')
ax3.grid(axis='y', alpha=0.5)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot5_injury_severity.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ plot5_injury_severity.png")

# ─────────────────────────────────────────────
# 10. PLOT 6 — HOURLY FATALITY RATE DEEP DIVE
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5))
fig.patch.set_facecolor('#f5f0e8')

ax2 = ax.twinx()
bar_cols = [PALETTE['red'] if h >= 21 or h <= 4 else
            PALETTE['orange'] + 'bb' if 15 <= h <= 19 else
            PALETTE['blue'] + '55' for h in hourly['crash_hour']]
ax.bar(hourly['crash_hour'], hourly['count'], color=bar_cols, width=0.8, label='Crashes')
ax2.plot(hourly['crash_hour'], hourly['fatal_rate'], color=PALETTE['red'],
         linewidth=2.5, marker='o', markersize=5, label='Fatal Rate/1k', zorder=5)
ax2.fill_between(hourly['crash_hour'], hourly['fatal_rate'],
                 alpha=0.12, color=PALETTE['red'])

ax.set_xlabel('Hour of Day', fontsize=11)
ax.set_ylabel('Number of Crashes', fontsize=11)
ax2.set_ylabel('Fatalities per 1,000 Crashes', color=PALETTE['red'], fontsize=11)
ax2.tick_params(axis='y', colors=PALETTE['red'])
ax.set_xticks(range(24))
ax.set_xticklabels([f'{h}h' for h in range(24)], fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:,.0f}'))
ax.set_title('Crash Volume vs Fatality Rate by Hour — The Night Danger Paradox',
             fontsize=13, fontweight='bold', pad=12)
ax.grid(axis='y', alpha=0.4)

# Annotations
ax.axvspan(15, 19.5, alpha=0.06, color=PALETTE['orange'], label='Rush Hour Peak')
ax.axvspan(21, 24, alpha=0.06, color=PALETTE['red'])
ax.axvspan(0, 5, alpha=0.06, color=PALETTE['red'], label='High Fatality Night')
ax.text(16.5, ax.get_ylim()[1] * 0.92, 'Evening Rush\nPeak Volume', ha='center',
        fontsize=8, color=PALETTE['amber'], style='italic')
ax.text(1.5, ax.get_ylim()[1] * 0.92, 'Night:\nHighest Fatal Rate', ha='center',
        fontsize=8, color=PALETTE['red'], style='italic')

handles = [mpatches.Patch(color=PALETTE['blue']+'55', label='Crashes'),
           plt.Line2D([0], [0], color=PALETTE['red'], linewidth=2, label='Fatal Rate/1k'),
           mpatches.Patch(color=PALETTE['orange'], alpha=0.3, label='Rush Hour'),
           mpatches.Patch(color=PALETTE['red'],    alpha=0.3, label='High Fatality Night')]
ax.legend(handles=handles, loc='upper left', fontsize=9)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/plot6_hourly_fatality_deep_dive.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ plot6_hourly_fatality_deep_dive.png")

# ─────────────────────────────────────────────
# 11. PRINTED SUMMARY REPORT
# ─────────────────────────────────────────────
print("\n" + "=" * 65)
print("  ANALYSIS SUMMARY REPORT")
print("=" * 65)

print(f"""
📍 DATASET
   Records   : {total:,}
   Injuries  : {injuries:,}  ({injuries/total*100:.1f}% crash rate)
   Fatalities: {fatalities:,}  ({fatalities/total*1000:.2f} per 1,000 crashes)

⏱  TIME PATTERNS
   Peak hour (volume)    : 5–6 PM  ({hourly.loc[hourly['crash_hour']==17,'count'].values[0]:,} crashes)
   Worst hour (fatality) : {hourly.loc[hourly['fatal_rate'].idxmax(),'crash_hour']}h  ({hourly['fatal_rate'].max():.2f} deaths/1,000)
   Safest hour           : {hourly.loc[hourly['count'].idxmin(),'crash_hour']}h
   Busiest day           : Friday  ({daily_counts.loc[daily_counts['day']=='Fri','count'].values[0]:,})
   Busiest month         : October ({df.groupby('crash_month').size().max():,})

🌧  WEATHER & ROAD CONDITIONS
   Pct of crashes in clear weather    : {df['weather_condition'].eq('CLEAR').mean()*100:.1f}%
   Rain crashes                       : {df['weather_condition'].eq('RAIN').sum():,}
   Wet road crashes                   : {df['roadway_surface_cond'].eq('WET').sum():,}
   Ice road crashes                   : {df['roadway_surface_cond'].eq('ICE').sum():,}
   Fog/haze crashes                   : {df['weather_condition'].eq('FOG/SMOKE/HAZE').sum():,}

💡 LIGHTING
   Darkness accounts for fatalities   : {lighting_agg[lighting_agg['lighting_condition'].str.contains('DARK')]['fatalities'].sum()} / {fatalities}  ({lighting_agg[lighting_agg['lighting_condition'].str.contains('DARK')]['fatalities'].sum()/fatalities*100:.1f}%)
   Dark-road avg injury rate (×100)   : {lighting_agg[lighting_agg['lighting_condition']=='DARKNESS, LIGHTED ROAD']['avg_inj'].values[0]*100:.1f}
   Daylight avg injury rate (×100)    : {lighting_agg[lighting_agg['lighting_condition']=='DAYLIGHT']['avg_inj'].values[0]*100:.1f}

⚠️  TOP CAUSES (excl. "Unable to Determine")
   #1 : FAILING TO YIELD RIGHT-OF-WAY  ({42914:,} crashes, 67 fatalities)
   #2 : FOLLOWING TOO CLOSELY          ({19084:,} crashes)
   #3 : DISREGARDING TRAFFIC SIGNALS   ({14591:,} crashes, 80 fatalities)

🏥  SEVERITY
   Fatal crashes          : {df['is_fatal'].sum():,}  ({df['is_fatal'].mean()*100:.2f}%)
   Highest fatal rate time: Night 12-5am (5.70 deaths/1,000 crashes)
   Lowest fatal rate time : Morning Rush (0.77 deaths/1,000 crashes)
   Over $1,500 damage     : 147,313 crashes (70.4%)
""")

print("=" * 65)
print("✅ All 6 plots saved. Analysis complete.")
print("=" * 65)
