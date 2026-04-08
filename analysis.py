import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os


# 📁 CREATE FOLDERS

charts_path = "outputs/charts"
os.makedirs("outputs/reports", exist_ok=True)
os.makedirs("outputs/charts", exist_ok=True)

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(charts_path, filename), dpi=300)
    plt.close()


# 📂 LOAD DATASET

try:
    df = pd.read_csv("marketing_funnel_dataset_updated.csv")
    print(" Dataset loaded successfully\n")
except FileNotFoundError:
    print(" Dataset not found! Check file path.")
    exit()

print(df.head())
print(df.tail())


# 🧹 DATA CLEANING

print(" Data Cleaning in Process...\n")

# Convert date
df['Date'] = pd.to_datetime(df['Date'])

# Handle missing values
df.fillna(0, inplace=True)

print(" Data Cleaning Completed Successfully\n")


# ⚙️ FEATURE ENGINEERING

print("\n⚙️ Creating features...")

# Conversion Rates
df['Visitor_to_Lead'] = df['Leads'] / df['Visitors']
df['Lead_to_Customer'] = df['Customers'] / df['Leads']

# Handle division errors
df.replace([np.inf, -np.inf], 0, inplace=True)
df.fillna(0, inplace=True)

# Cost Metrics
df['Cost_per_Lead'] = df['Ad_Spend'] / df['Leads']
df['Cost_per_Customer'] = df['Ad_Spend'] / df['Customers']

df.replace([np.inf, -np.inf], 0, inplace=True)

print(" Features created successfully")


# 📊 ANALYSIS

print("\n Analysis in process...")

# Funnel Summary
total_visitors = df['Visitors'].sum()
total_leads = df['Leads'].sum()
total_customers = df['Customers'].sum()

print("\n Funnel Summary:")
print("Visitors:", total_visitors)
print("Leads:", total_leads)
print("Customers:", total_customers)

print("\n Conversion Rates:")
print("Visitor → Lead:", total_leads / total_visitors)
print("Lead → Customer:", total_customers / total_leads)

# Channel Analysis
channel_perf = df.groupby('Channel')[['Visitors','Leads','Customers']].sum()
print("\n Channel Performance:\n", channel_perf)

# Campaign Analysis
campaign_perf = df.groupby('Campaign')[['Visitors','Leads','Customers']].sum()

# Device Analysis
device_perf = df.groupby('Device_Type')[['Visitors','Leads','Customers']].sum()

# Region Analysis
region_perf = df.groupby('Region')[['Visitors','Leads','Customers']].sum()

# Drop-off
df['Drop_Visitor_to_Lead'] = df['Visitors'] - df['Leads']
df['Drop_Lead_to_Customer'] = df['Leads'] - df['Customers']

drop = df[['Drop_Visitor_to_Lead','Drop_Lead_to_Customer']].sum()
print("\n Drop-off Analysis:\n", drop)

print("\n Analysis completed successfully")


# 📊 VISUALIZATION

print("\n Visualization in process...")

# 1. Funnel Overview
plt.figure()
plt.bar(['Visitors','Leads','Customers'],
        [total_visitors, total_leads, total_customers])
plt.title("Marketing Funnel Overview")
save_plot("funnel.png")
print(" Funnel chart saved")

# 2. Channel Performance
plt.figure()
channel_perf.plot(kind='bar')
plt.title("Channel Performance")
save_plot("channel_performance.png")
plt.close()
print(" Channel chart saved")

# 3. Campaign Performance
plt.figure()
campaign_perf.plot(kind='bar')
plt.title("Campaign Performance")
save_plot("campaign_performance.png")
plt.close()

# 4. Device Performance
plt.figure()
device_perf.plot(kind='bar')
plt.title("Device Performance")
save_plot("device_performance.png")
plt.close()

# 5. Region Performance
plt.figure()
region_perf.plot(kind='bar')
plt.title("Region Performance")
save_plot("region_performance.png")
plt.close()

# 6. Ad Spend
plt.figure()
df.groupby('Channel')['Ad_Spend'].sum().plot(kind='bar')
plt.title("Ad Spend by Channel")
save_plot("ad_spend.png")
plt.close()

# 7. Trend Analysis
trend = df.groupby('Date')[['Visitors','Leads','Customers']].sum()

plt.figure()
trend.plot()
plt.title("Funnel Trend Over Time")
save_plot("trend.png")
plt.close()

# 8. Correlation Heatmap
plt.figure()
corr = df[['Visitors','Leads','Customers','Ad_Spend']].corr()
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
save_plot("correlation.png")
plt.close()

print("\n All Visualizations saved successfully")


# 🧠 INSIGHTS

print("\n Generating Insights...")

best_channel = channel_perf['Customers'].idxmax()
best_campaign = campaign_perf['Customers'].idxmax()
best_device = device_perf['Customers'].idxmax()
best_region = region_perf['Customers'].idxmax()

print("\n KEY INSIGHTS:")
print(" Best Channel:", best_channel)
print(" Best Campaign:", best_campaign)
print(" Best Device:", best_device)
print(" Best Region:", best_region)
print(" Biggest Drop Stage:", drop.idxmax())


# 💾 SAVE CLEANED DATA

df.to_csv("outputs/cleaned_marketing_funnel_data.csv", index=False)
print("\n Cleaned dataset saved")


# 🎉 FINAL MESSAGE

print("\n PROJECT COMPLETED SUCCESSFULLY!")