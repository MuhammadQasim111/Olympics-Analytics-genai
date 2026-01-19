import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="Olympics Analytics & GenAI Copilot",
    layout="wide"
)

# ----------------------------------
# LOAD DATA & TRANSFORMATION
# ----------------------------------
@st.cache_data
def load_and_prep_data():
    # Load raw event-level data
    # Considering "null" string as NaN if it was written so in CSV, but pandas might define it as string if quoted.
    # We'll explicitly handle "null" string as NaN.
    if not os.path.exists("olympics.csv"):
        st.error("olympics.csv not found in the current directory.")
        return pd.DataFrame() # Return empty to avoid crash

    raw_df = pd.read_csv("olympics.csv", na_values=["null", "NULL", "NaN"])
    
    # ----------------------------------
    # DATA TRANSFORMATION LAYER
    # ----------------------------------
    # We need to turn athlete-event rows into Country-Year-Sport aggregated stats
    
    # 1. Clean Medal column
    # If using na_values, medals will vary. Let's inspect.
    # In the raw file view, medals were "Gold", "Silver", "Bronze", "null".
    # We want to count medals.
    
    # Fill nan with something we can filter out or just ignore
    raw_df['medal'] = raw_df['medal'].fillna('NoMedal')
    
    # One-hot encode Medals for counting
    dummies = pd.get_dummies(raw_df['medal'])
    
    # Ensure all columns exist even if not present in slice (rare but safe)
    for m in ['Gold', 'Silver', 'Bronze']:
        if m not in dummies.columns:
            dummies[m] = 0
            
    raw_df = pd.concat([raw_df, dummies[['Gold', 'Silver', 'Bronze']]], axis=1)
    
    # 2. Aggregation
    # Group by Year, Team (Country), Sport
    # We use 'team' as 'Country' based on instructions. 
    # Also 'noc' could be used, but 'team' is more readable usually (though duplicates exist like "China" vs "China-1").
    # We will stick to 'team' for now as requested or 'noc' if 'team' is messy? 
    # The assumed schema used "Country". Let's map 'team' to 'Country'.
    
    # Note: A single event (e.g. Basketball Team) has multiple athletes. 
    # Summing 'Gold' for all athletes in a team event would inflate medal counts (12 golds for 1 basketball win).
    # STRICTLY SPEAKING, to count "Medals" for a country properly, we should deduplicate by Event first.
    # However, for a simplified logical proxy (and since we don't know which events are team vs individual easily without more metadata),
    # we will use the prompt's implied simple aggregation or try to be smarter.
    # Prompt says: "Total Records: ... Countries: ... Sports: ..."
    # Let's try to deduplicate by Event for Medal counts to be accurate.
    # (Year, Sport, Event, Medal, Team) -> unique medal awarded.
    
    # Let's create a "Medal_Won" df
    medals_df = raw_df[raw_df['medal'].isin(['Gold', 'Silver', 'Bronze'])].drop_duplicates(subset=['year', 'sport', 'event', 'team', 'medal'])
    
    # Group this for medal counts
    medal_counts = medals_df.groupby(['year', 'team', 'sport'])[['Gold', 'Silver', 'Bronze']].sum().reset_index()
    medal_counts['Total_Medals'] = medal_counts['Gold'] + medal_counts['Silver'] + medal_counts['Bronze']
    
    # Count Athletes (raw_df has all participants)
    athlete_counts = raw_df.groupby(['year', 'team', 'sport'])['id'].nunique().reset_index().rename(columns={'id': 'Athletes'})
    
    # Merge
    final_df = pd.merge(medal_counts, athlete_counts, on=['year', 'team', 'sport'], how='outer').fillna(0)
    
    # Feature Renaming and Type fixing
    final_df.rename(columns={'team': 'Country', 'year': 'Year', 'sport': 'Sport'}, inplace=True)
    
    # Fix Types
    final_df['Year'] = final_df['Year'].astype(int)
    final_df['Total_Medals'] = final_df['Total_Medals'].astype(int)
    final_df['Gold'] = final_df['Gold'].astype(int)
    final_df['Silver'] = final_df['Silver'].astype(int)
    final_df['Bronze'] = final_df['Bronze'].astype(int)
    final_df['Athletes'] = final_df['Athletes'].astype(int)

    # Host Country (Optional data not in basic scrape typically, but we'll leave placeholder logic or list)
    # The prompt code relies on "Host_Country" column being potentially present. 
    # We don't have it in the raw CSV. We can skip or add a simple mapper if we want to be fancy.
    # For now, we will leave it out or add a partial map.
    # Let's add a placeholder for standard code compatibility
    final_df['Host_Country'] = None 
    
    return final_df

df = load_and_prep_data()

# ----------------------------------
# SIDEBAR
# ----------------------------------
st.sidebar.title("Controls")

if not df.empty:
    selected_country = st.sidebar.selectbox(
        "Select Country", ["All"] + sorted(df["Country"].unique().astype(str))
    )
    selected_sport = st.sidebar.selectbox(
        "Select Sport", ["All"] + sorted(df["Sport"].unique().astype(str))
    )
    
    min_year = int(df["Year"].min())
    max_year = int(df["Year"].max())
    
    year_range = st.sidebar.slider(
        "Select Year Range",
        min_year,
        max_year,
        (min_year, max_year)
    )

    # Hidden Copilot Settings (Moved from sidebar to internal state to prevent misuse)
    if 'selected_model_id' not in st.session_state:
        st.session_state.selected_model_id = "gemini-2.5-flash"
    
    selected_model_id = st.session_state.selected_model_id

    # ----------------------------------
    # FILTER DATA
    # ----------------------------------
    filtered_df = df[
        (df["Year"] >= year_range[0]) &
        (df["Year"] <= year_range[1])
    ]

    if selected_country != "All":
        filtered_df = filtered_df[filtered_df["Country"] == selected_country]

    if selected_sport != "All":
        filtered_df = filtered_df[filtered_df["Sport"] == selected_sport]
else:
    st.warning("No data loaded. Please check olympics.csv")
    st.stop()

# ----------------------------------
# TITLE
# ----------------------------------
st.title("🏅 Olympics Performance Analytics & GenAI Copilot")
st.markdown("""
**Client Context:**  
Pre-Olympics strategic analytics inspired by large-scale sporting ecosystems (e.g., FIFA).  
Focus on **performance trends, medal efficiency, and strategic forecasting**.
""")

# ----------------------------------
# SECTION 1: DATA OVERVIEW
# ----------------------------------
st.header("1️⃣ Dataset Overview")

col1, col2, col3 = st.columns(3)
col1.metric("Total Records", filtered_df.shape[0])
col2.metric("Countries", filtered_df["Country"].nunique())
col3.metric("Sports", filtered_df["Sport"].nunique())

st.dataframe(filtered_df.head(), width="stretch")

# ----------------------------------
# SECTION 2: TEMPORAL ANALYSIS
# ----------------------------------
st.header("2️⃣ Medal Trends Over Time")

medals_by_year = (
    filtered_df.groupby("Year")["Total_Medals"]
    .sum()
    .reset_index()
)

if not medals_by_year.empty:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=medals_by_year, x="Year", y="Total_Medals", marker="o", ax=ax)
    ax.set_title("Total Medals Over Time")
    st.pyplot(fig)
else:
    st.info("No data to display trends.")

# ----------------------------------
# SECTION 3: COUNTRY PERFORMANCE
# ----------------------------------
st.header("3️⃣ Country Performance Analysis")

country_medals = (
    filtered_df.groupby("Country")["Total_Medals"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

if not country_medals.empty:
    fig, ax = plt.subplots(figsize=(10, 5))
    country_medals.plot(kind="bar", ax=ax, color='skyblue')
    ax.set_title("Top 10 Countries by Total Medals")
    ax.set_ylabel("Total Medals")
    plt.xticks(rotation=45)
    st.pyplot(fig)
else:
    st.info("No data for country performance.")

# ----------------------------------
# SECTION 4: SPORT CONTRIBUTION
# ----------------------------------
st.header("4️⃣ Sport Contribution to Medals")

sport_medals = (
    filtered_df.groupby("Sport")["Total_Medals"]
    .sum()
    .sort_values(ascending=False)
    .head(15) # Limit to top 15 for readability
)

if not sport_medals.empty:
    fig, ax = plt.subplots(figsize=(10, 5))
    sport_medals.plot(kind="bar", ax=ax, color='salmon')
    ax.set_title("Top 15 Sports by Medals")
    ax.set_ylabel("Total Medals")
    plt.xticks(rotation=45)
    st.pyplot(fig)
else:
    st.info("No data for sport contribution.")

# ----------------------------------
# SECTION 5: HOST COUNTRY EFFECT
# ----------------------------------
st.header("5️⃣ Host Nation Advantage")

if filtered_df["Host_Country"].notna().any():
    host_df = filtered_df[filtered_df["Country"] == filtered_df["Host_Country"]]
    non_host_df = filtered_df[filtered_df["Country"] != filtered_df["Host_Country"]]

    host_avg = host_df["Total_Medals"].mean() if not host_df.empty else 0
    non_host_avg = non_host_df["Total_Medals"].mean() if not non_host_df.empty else 0

    col1, col2 = st.columns(2)
    col1.metric("Avg Medals (Host Nation)", round(host_avg, 2))
    col2.metric("Avg Medals (Non-Host)", round(non_host_avg, 2))
else:
    st.info("Host country data not available in this dataset version.")

# ----------------------------------
# SECTION 6: FEATURE ENGINEERING
# ----------------------------------
st.header("6️⃣ Performance Efficiency Metrics")

# Avoid SettingWithCopyWarning
analysis_df = filtered_df.copy()
analysis_df["Medal_Efficiency"] = analysis_df["Total_Medals"] / analysis_df["Athletes"]
analysis_df["Gold_Ratio"] = analysis_df["Gold"] / analysis_df["Total_Medals"].replace(0, 1) # Avoid div by zero

st.dataframe(
    analysis_df[["Country", "Year", "Medal_Efficiency", "Gold_Ratio"]].dropna().head(),
    width="stretch"
)

# ----------------------------------
# SECTION 7: CLUSTERING COUNTRIES
# ----------------------------------
st.header("7️⃣ Country Performance Clustering")

# Aggregate global stats for clustering (not just filtered range, or use filtered?)
# Usually clustering is better on the filtered view to show dynamic shifts, or global to show overall tiers.
# We'll use the filtered view roughly, or better: aggregate by Country from current selection context.
cluster_prep = (
    analysis_df.groupby("Country")[["Gold", "Silver", "Bronze", "Total_Medals"]]
    .mean()
)

if len(cluster_prep) > 3:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(cluster_prep)

    kmeans = KMeans(n_clusters=3, random_state=42)
    cluster_prep["Cluster"] = kmeans.fit_predict(scaled)

    st.dataframe(cluster_prep.sort_values("Cluster"), width="stretch")
    
    st.write("Cluster Centers (Standardized):")
    st.dataframe(pd.DataFrame(kmeans.cluster_centers_, columns=cluster_prep.columns[:-1]))
else:
    st.warning("Not enough countries to perform clustering (need > 3).")

# ----------------------------------
# SECTION 8: MEDAL FORECASTING
# ----------------------------------
st.header("8️⃣ Medal Trend Forecasting")

country_forecast = st.selectbox(
    "Select Country for Forecast",
    sorted(df["Country"].unique().astype(str)),
    index=0 if len(df) > 0 else None
)

country_df = df[df["Country"] == country_forecast].sort_values("Year")

if country_df.shape[0] > 2:
    X = country_df[["Year"]]
    y = country_df["Total_Medals"]

    model = LinearRegression()
    model.fit(X, y)

    future_year = st.number_input("Forecast Year", value=2028)
    prediction = model.predict([[future_year]])

    st.metric(
        f"Predicted Medals for {country_forecast} in {future_year}",
        round(max(0, prediction[0]), 1) # Clamp to 0
    )
    st.caption("⚠ Linear trend assumes structural stability; shocks like funding or hosting not modeled.")
    
    # Show trend
    fig, ax = plt.subplots()
    ax.scatter(X, y, color='blue', label='Actual')
    ax.plot(X, model.predict(X), color='red', label='Trend')
    ax.set_title(f"{country_forecast} Medal Trend")
    ax.legend()
    st.pyplot(fig)
else:
    st.warning("Not enough data points for this country to forecast (need > 2 Olympics).")

# ----------------------------------
# SECTION 9: GENAI – OLYMPICS COPILOT (REAL)
# ----------------------------------
import google.generativeai as genai
from duckduckgo_search import DDGS

st.header("🤖 Olympics GenAI Copilot (Powered by Gemini & Web Search)")

# Configure Gemini
# ----------------------------------
# SECURITY NOTE: Using Streamlit secrets is the recommended way to handle API keys.
# We check st.secrets first, then fallback to the provided key with a warning.
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "AIzaSyDRDkrsXAmXJ0FrR8wAIigOtElqUADt3hw")

if GEMINI_API_KEY == "AIzaSyDRDkrsXAmXJ0FrR8wAIigOtElqUADt3hw":
    st.sidebar.warning("Using fallback API Key. For better security, set GEMINI_API_KEY in streamlit secrets.")

try:
    genai.configure(api_key=GEMINI_API_KEY)
except Exception as e:
    st.error(f"Error configuring Gemini: {e}")

st.markdown("""
Ask strategic questions like:
- *What are the latest updates on the 2024 or 2028 Olympics?*
- *Which countries are improving fastest?*
- *What is the strategic focus for Host Nations?*
""")

user_question = st.text_area("Ask the Copilot")

def search_web(query, max_results=5):
    """Performs a web search using DuckDuckGo with error handling."""
    try:
        # Note: DDGS usage as a context manager is preferred
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
            if not results:
                return "No relevant web results found."
            return "\n".join([f"- **{r['title']}**: {r['body']} (Source: {r['href']})" for r in results])
    except Exception as e:
        return f"Web search currently unavailable. (Error: {e})"

def olympics_copilot_real(question, data_summary, model_id):
    """
    RAG-style Copilot:
    1. Analysis of internal data (passed as summary).
    2. Web search for external context.
    3. Synthesis by chosen Gemini model.
    """
    # 1. Get Web Context
    status_placeholder = st.empty()
    status_placeholder.info("🔍 Searching the web for the latest Olympic news...")
    web_context = search_web(f"Olympics 2024 2028 {question}")
    
    # 2. Construct Prompt
    status_placeholder.info("🧠 Analyzing data and synthesizing response...")
    prompt = f"""
    You are a Senior Olympics Sports Analyst and Strategic Consultant. Your goal is to provide deep, actionable insights.
    
    ### USER QUESTION:
    {question}
    
    ### INTERNAL DATA CONTEXT (Historical Trends):
    {data_summary}
    
    ### EXTERNAL WEB CONTEXT (Latest News & Events):
    {web_context}
    
    ### INSTRUCTIONS:
    1. Integrate BOTH internal historical data and external web search results.
    2. If the question is about recent events (like 2024 Paris), prioritize the web search results.
    3. If the question is about historical trends, use the internal data.
    4. Provide a strategic, professional, and business-oriented answer.
    5. Cite specific web sources or data points where appropriate.
    6. Use professional formatting (bullet points, bold text).
    7. Be concise but thorough.
    
    Output your analysis below:
    """
    
    # 3. Call Gemini
    try:
        model = genai.GenerativeModel(model_id)
        response = model.generate_content(prompt)
        status_placeholder.empty()
        return response.text
    except Exception as e:
        status_placeholder.empty()
        return f"### ❌ Error Generating Insight with {model_id}\n\n{e}"

if st.button("Get Insight"):
    if user_question:
        # Prepare a lightweight summary of the dataset to fit in context
        top_countries = df.groupby("Country")["Total_Medals"].sum().sort_values(ascending=False).head(5).to_dict()
        total_athletes = df["Athletes"].sum()
        latest_year = df["Year"].max()
        
        data_summary = f"""
        Total Athletes in Database: {total_athletes}
        Latest Data Year: {latest_year}
        Top 5 Historical Countries (Total Medals): {top_countries}
        """
        
        response = olympics_copilot_real(user_question, data_summary, selected_model_id)
        st.write(response)
    else:
        st.warning("Please enter a question.")

# ----------------------------------
# FOOTER
# ----------------------------------
st.markdown("---")
st.markdown(
    "**Built as a pre-Olympics strategic analytics & GenAI prototype for global sports organizations.**"
)
