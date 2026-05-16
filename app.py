import streamlit as st
import pandas as pd
import plotly.express as px
import folium
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier

#streamlit run app.py
# --- 1. SETUP & CONFIGURATION ---
st.set_page_config(page_title="Olist Analytics Dashboard", page_icon="📦", layout="wide")

st.title("📦 Olist E-Commerce Analytics Dashboard")
st.markdown("### Master's Project: End-to-End Data Science Pipeline")
st.markdown("---")

# --- 2. DATA LOADING & ML TRAINING ---
@st.cache_data
def load_data():
    df = pd.read_csv('data/processed/master_financial_data_v2.csv')
    
    if 'order_delivered_customer_date' in df.columns:
        df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
        df['order_delivered_customer_date'] = pd.to_datetime(df['order_delivered_customer_date'])
        df['order_estimated_delivery_date'] = pd.to_datetime(df['order_estimated_delivery_date'])
        df['delivery_days'] = (df['order_delivered_customer_date'] - df['order_purchase_timestamp']).dt.days
        
        # Recreate the ML target and features
        df['is_late'] = (df['order_delivered_customer_date'] > df['order_estimated_delivery_date']).astype(int)
        df['product_volume_cm3'] = df['product_length_cm'] * df['product_width_cm'] * df['product_height_cm']
        df['freight_ratio'] = df['freight_value'] / df['price']
        df['is_interstate'] = (df['customer_state'] != df['seller_state']).astype(int)

    # --- THE FIX FOR THE BLANK MAP ---
    # If the map coordinates are missing, fetch them from the raw zip code dataset!
    if 'customer_lat' not in df.columns and 'customer_zip_code_prefix' in df.columns:
        try:
            # 1. Load the raw geolocation dataset
            geo_df = pd.read_csv('data/raw/olist_geolocation_dataset.csv')
            
            # 2. Olist has multiple coordinates per zip code, so we drop duplicates to get 1 dot per zip code
            geo_df = geo_df.drop_duplicates(subset=['geolocation_zip_code_prefix'])
            
            # 3. Merge the Latitude and Longitude into our main DataFrame
            df = df.merge(
                geo_df[['geolocation_zip_code_prefix', 'geolocation_lat', 'geolocation_lng']], 
                left_on='customer_zip_code_prefix', 
                right_on='geolocation_zip_code_prefix', 
                how='left'
            )
            
            # 4. Rename them so the map code recognizes them
            df.rename(columns={
                'geolocation_lat': 'customer_lat', 
                'geolocation_lng': 'customer_lng'
            }, inplace=True)
            
        except FileNotFoundError:
            st.warning("Could not locate 'data/raw/olist_geolocation_dataset.csv' to draw the map dots.")
    # ----------------------------------
            
    return df

@st.cache_resource
def train_logistics_model(df):
    features = ['price', 'freight_value', 'product_weight_g', 'product_volume_cm3', 'freight_ratio', 'is_interstate']
    ml_data = df[features + ['is_late']].dropna()
    
    X = ml_data[features]
    y = ml_data['is_late']
    
    # Train a lightweight version of the model for web speed
    model = RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced', max_depth=10)
    model.fit(X, y)
    return model, features

with st.spinner("Loading Data & Booting AI Model..."):
    df = load_data()
    ml_model, ml_features = train_logistics_model(df)

# --- 3. SIDEBAR: ML PREDICTOR ---
st.sidebar.header("🤖 AI Logistics Predictor")
st.sidebar.markdown("Enter package details to predict if it will be delayed.")

# Interactive widgets for user input
input_price = st.sidebar.number_input("Product Price (BRL)", min_value=0.0, value=150.0)
input_freight = st.sidebar.number_input("Freight Cost (BRL)", min_value=0.0, value=25.0)
input_weight = st.sidebar.number_input("Weight (grams)", min_value=0.0, value=1000.0)
input_volume = st.sidebar.number_input("Volume (cm³)", min_value=0.0, value=5000.0)
input_interstate = st.sidebar.selectbox("Is Interstate Delivery?", options=["No", "Yes"])

if st.sidebar.button("Predict Delivery Status", type="primary"):
    # Format the input for the model
    freight_ratio = input_freight / input_price if input_price > 0 else 0
    is_inter = 1 if input_interstate == "Yes" else 0
    
    input_data = pd.DataFrame([[
        input_price, input_freight, input_weight, input_volume, freight_ratio, is_inter
    ]], columns=ml_features)
    
    # THE FIX: Get exact probabilities instead of a simple 0 or 1
    probabilities = ml_model.predict_proba(input_data)[0]
    late_risk_percentage = probabilities[1] * 100 # Probability of Class 1 (Late)
    
    st.sidebar.markdown("### Prediction Result:")
    
    # Show the exact math to the user
    st.sidebar.write(f"**Calculated Delay Risk:** {late_risk_percentage:.1f}%")
    
    # Set a custom business threshold (e.g., flag anything with a risk > 30%)
    RISK_THRESHOLD = 30.0 
    
    if late_risk_percentage >= RISK_THRESHOLD:
        st.sidebar.error("⚠️ HIGH RISK: This order exceeds the acceptable risk threshold. Recommend upgrading carrier.")
        # Optional: Add a visual progress bar
        st.sidebar.progress(int(late_risk_percentage))
    else:
        st.sidebar.success("✅ ON TRACK: Model predicts this order will arrive safely on time.")
        st.sidebar.progress(int(late_risk_percentage))

# --- 4. TOP-LEVEL METRICS (KPIs) ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Revenue", f"R$ {df['payment_value'].sum():,.0f}")
with col2:
    st.metric("Total Orders", f"{df['order_id'].nunique():,}")
with col3:
    st.metric("Avg Order Value", f"R$ {df['payment_value'].mean():,.2f}")
with col4:
    if 'delivery_days' in df.columns:
        st.metric("Avg Delivery Time", f"{df['delivery_days'].mean():.1f} Days")

st.markdown("---")

# --- 5. DASHBOARD TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📑 Executive Summary", 
    "💰 Financial Overview", 
    "🚚 Logistics Insights", 
    "🗺️ Geographic Map"
])

# --- TAB 1: EXECUTIVE SUMMARY (NEW) ---
with tab1:
    st.markdown("## 🎯 Strategic Business Recommendations")
    st.markdown("Based on rigorous exploratory data analysis, statistical hypothesis testing, and machine learning models, we have identified three critical interventions to scale Olist's profitability and customer retention.")
    
    st.markdown("---")
    
    # Insight 1: Logistics
    st.subheader("1. Implement Volume-Based Freight Tiering")
    st.info("**The Observation:** Our Random Forest logistics model identified that physical package volume—not geographic distance—is the primary cause of late deliveries.")
    st.warning("**The Implication:** Standard shipping carriers are failing at handling bulky items. Customers buying high-value, heavy items are consistently receiving poor delivery experiences, risking churn.")
    st.success("**The Recommendation:** Route any package exceeding standard volume thresholds directly to specialized heavy-freight carriers. Accept a slightly higher upfront freight cost to guarantee delivery timelines and protect brand trust.")
    
    st.markdown("---")
    
    # Insight 2: Financials
    st.subheader("2. Launch the 'Olist Black' VIP Program")
    st.info("**The Observation:** Mathematical anomaly detection (IQR) proved that 8% of transactions exceed R$ 381, identifying a concentrated segment of 'Whale' customers.")
    st.warning("**The Implication:** Currently, a customer spending R$ 2,000 receives the exact same post-purchase experience as a customer spending R$ 20. Losing a Whale customer hurts the platform mathematically more than losing an average buyer.")
    st.success("**The Recommendation:** Automatically enroll customers crossing the R$ 381 lifetime threshold into a VIP tier offering prioritized support and subsidized freight, directly targeting retention of the most profitable 8%.")

    st.markdown("---")
    
    # Insight 3: Geography
    st.subheader("3. Subsidize Northern/Western Micro-Fulfillment")
    st.info("**The Observation:** Geospatial mapping reveals extreme revenue centralization in the Southeast (SP & RJ), while Northern and Western states show sparse density.")
    st.warning("**The Implication:** Olist is missing massive market potential in these remote regions because high freight costs and long delivery times from Southeastern warehouses choke out buyer intent.")
    st.success("**The Recommendation:** Incentivize top-performing sellers to stage inventory in Northern/Western micro-fulfillment centers. Dropping the freight ratio in these specific zones will immediately capture market share from competitors.")

# --- TAB 2: FINANCIALS ---
with tab2:
    st.markdown("### 📈 Revenue Growth & Fiscal Trends")
    
    # 1. TIME-SERIES: Monthly Revenue Trend
    # Create a Year-Month column for clean grouping
    df['month_year'] = df['order_purchase_timestamp'].dt.to_period('M').astype(str)
    monthly_rev = df.groupby('month_year')['payment_value'].sum().reset_index()
    
    fig_trend = px.line(monthly_rev, x='month_year', y='payment_value', markers=True,
                        title="Total Platform Revenue over Time (BRL)",
                        color_discrete_sequence=['#1f77b4'])
    # Clean up the layout
    fig_trend.update_layout(xaxis_title="Month", yaxis_title="Revenue (R$)")
    st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("---")
    
    # 2. SPLIT LAYOUT: Payment Methods & Anomaly Detection
    colA, colB = st.columns(2)
    
    with colA:
        st.markdown("#### Revenue by Payment Method")
        pay_df = df.groupby('payment_type')['payment_value'].sum().reset_index()
        fig_pay = px.pie(pay_df, values='payment_value', names='payment_type', hole=0.4, 
                         color_discrete_sequence=px.colors.sequential.Teal)
        fig_pay.update_layout(margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig_pay, use_container_width=True)

    with colB:
        st.markdown("#### Customer Spending Distribution")
        st.caption("Statistical Anomaly Detection: Identifying 'Whale' Customers")
        
        # Filter extreme outliers just so the chart is readable (zoom in under 1500 BRL)
        dist_df = df[df['payment_value'] < 1500]
        fig_dist = px.histogram(dist_df, x='payment_value', nbins=50,
                                color_discrete_sequence=['#8c564b'])
        
        # Draw the mathematical IQR line we discovered in Milestone 2
        fig_dist.add_vline(x=381, line_dash="dash", line_color="red", line_width=3,
                           annotation_text="Top 8% Threshold (R$ 381)", annotation_position="top right")
        
        fig_dist.update_layout(xaxis_title="Order Value (R$)", yaxis_title="Number of Orders",
                               margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig_dist, use_container_width=True)
        
    st.info("**Business Insight:** The red dashed line represents the mathematical upper bound (IQR) of normal customer spending. Customers spending over **R$ 381** represent the top 8% of VIP 'Whale' accounts, highlighting a massive opportunity for a targeted loyalty program.")

# --- TAB 3: LOGISTICS ---
with tab3:
    st.markdown("### 🚚 Supply Chain & Delivery Performance")
    
    if 'order_estimated_delivery_date' in df.columns and 'order_delivered_customer_date' in df.columns:
        # 1. Calculate Delivery Variance (Negative = Early, Positive = Late)
        df['delivery_variance_days'] = (df['order_delivered_customer_date'] - df['order_estimated_delivery_date']).dt.days
        
        colC, colD = st.columns(2)
        
        with colC:
            st.markdown("#### Delivery Variance (Early vs. Late)")
            st.caption("How accurate are our delivery estimates?")
            
            # Filter extreme outliers for a clean chart (-30 days early to +30 days late)
            var_df = df[(df['delivery_variance_days'] >= -30) & (df['delivery_variance_days'] <= 30)]
            
            fig_var = px.histogram(var_df, x='delivery_variance_days', nbins=60,
                                   color='is_late',
                                   color_discrete_map={0: '#2ca02c', 1: '#d62728'},
                                   labels={'is_late': 'Status'})
            
            # Add a mathematical threshold line at 0 (The promised delivery date)
            fig_var.add_vline(x=0, line_dash="dash", line_color="black", line_width=2,
                              annotation_text="Promised Date", annotation_position="top right")
            
            fig_var.update_layout(xaxis_title="Days Early (-) vs. Days Late (+)",
                                  yaxis_title="Number of Orders",
                                  legend_title="Is Late?",
                                  margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig_var, use_container_width=True)

        with colD:
            st.markdown("#### Root Cause: Physical Bulk vs. Delays")
            st.caption("Visualizing the Random Forest Model's Top Feature")
            
            # Use a box plot to prove that Late items are physically larger
            # We drop missing volume data just for this specific chart
            box_df = df.dropna(subset=['product_volume_cm3', 'is_late'])
            
            fig_box = px.box(box_df, x='is_late', y='product_volume_cm3',
                             color='is_late',
                             color_discrete_map={0: '#2ca02c', 1: '#d62728'},
                             labels={'is_late': 'Status'})
            
            # We MUST use a logarithmic scale because package sizes vary wildly (jewelry vs. furniture)
            fig_box.update_layout(yaxis_type="log",
                                  xaxis_title="Delivery Status (0 = On Time, 1 = Late)",
                                  yaxis_title="Product Volume (cm³) [Logarithmic Scale]",
                                  showlegend=False,
                                  margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig_box, use_container_width=True)
            
        st.info("**AI Logistics Insight:** The histogram on the left shows our logistics buffer (most packages arrive well before the promised date). However, the box plot on the right visually validates our Random Forest model: the median physical volume for **Late** packages (red) is mathematically higher than **On-Time** packages (green). Bulk, not just distance, breaks the supply chain.")
    else:
        st.warning("Estimated delivery dates not available to calculate logistics performance.")

# --- TAB 3: GEOGRAPHY ---
with tab4:
    st.subheader("Customer Distribution Map")
    st.write("Zoom in to see order densities across Brazil.")
    
    m = folium.Map(location=[-14.2350, -51.9253], zoom_start=4)
    
    if 'customer_lat' in df.columns and 'customer_lng' in df.columns:
        sample_geo = df[['customer_lat', 'customer_lng']].dropna().sample(n=min(1000, len(df)))
        for idx, row in sample_geo.iterrows():
            folium.CircleMarker(
                location=[row['customer_lat'], row['customer_lng']],
                radius=2, color='blue', fill=True
            ).add_to(m)
            
    # THE FIX IS HERE: Add returned_objects=[] to stop the infinite syncing
    st_folium(m, width=1200, height=500, returned_objects=[])