import streamlit as st
import pandas as pd
import numpy as np
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import math
from datetime import datetime
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
import difflib

# Idhi kachitanga FIRST streamlit command ayyundali! Deeni mundu st.title undakudadu.
st.set_page_config(page_title="FarmLink Local", layout="wide", page_icon="🌾")

# Aa taruvathenu nuvvu title ivvali
st.title("FarmLink Local: Connecting Farmers and Buyers in Your Area")

# --- Custom CSS for Styling ---
st.markdown("""
<style>
    .metric-card { background-color: #f8fbf5; border: 1px solid #dce4d8; padding: 15px; border-radius: 8px; }
    .stButton>button { width: 100%; border-radius: 6px; font-weight: bold; }
    .badge { background-color: #eef5ec; color: #174a30; padding: 3px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# --- Mock Data & Session State Initialization ---
AREAS = {
    "MVP Colony": {"lat": 17.744, "lng": 83.338},
    "Gajuwaka": {"lat": 17.690, "lng": 83.201},
    "Madhurawada": {"lat": 17.820, "lng": 83.342},
    "Rushikonda": {"lat": 17.782, "lng": 83.385},
    "NAD Junction": {"lat": 17.746, "lng": 83.213}
}

DEFAULT_STOCK = [
    {"id": 1, "farmer": "Lakshmi Ganesh Stores", "crop": "Tomato", "qty": 140, "price": 24, "area": "Madhurawada", "harvest": "2026-06-15", "notes": "Fresh, crates ready"},
    {"id": 2, "farmer": "Avinash HOMES", "crop": "Spinach", "qty": 80, "price": 18, "area": "MVP Colony", "harvest": "2026-06-16", "notes": "Same-day harvest"},
    {"id": 3, "farmer": "PEDDI Fields", "crop": "Rice", "qty": 520, "price": 41, "area": "Gajuwaka", "harvest": "2026-06-10", "notes": "New season grain"},
    {"id": 4, "farmer": "Dibya Vegetables", "crop": "Tomato", "qty": 300, "price": 20, "area": "Gajuwaka", "harvest": "2026-06-12", "notes": "Medium grade"},
    {"id": 5, "farmer": "Swarna kumari foods", "crop": "Onion", "qty": 300, "price": 20, "area": "Rushikonda", "harvest": "2026-06-12", "notes": "Medium grade"},
    {"id": 6, "farmer": "puspha saruku", "crop": "Cabbage", "qty": 220, "price": 30, "area": "Gajuwaka", "harvest": "2026-06-10", "notes": "New season grain"},
    {"id": 7, "farmer": "Chikiri cauliflowers", "crop": "Cauliflower", "qty": 200, "price": 25, "area": "MVP Colony", "harvest": "2026-06-11", "notes": "New season grain"},
    {"id": 8, "farmer": "Hamza ali mazaari", "crop": "Onion", "qty": 200, "price": 22, "area": "MVP Colony", "harvest": "2026-06-11", "notes": "New season grain"}
]

if 'role' not in st.session_state:
    st.session_state.role = "Buyer"
if 'stock' not in st.session_state:
    st.session_state.stock = DEFAULT_STOCK.copy()
if 'orders' not in st.session_state:
    st.session_state.orders = []
if 'current_area' not in st.session_state:
    st.session_state.current_area = list(AREAS.keys())[0]
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# --- Helper Functions ---
def calculate_distance(area1, area2):
    """Haversine distance calculation in KM"""
    lat1, lng1 = AREAS[area1]['lat'], AREAS[area1]['lng']
    lat2, lng2 = AREAS[area2]['lat'], AREAS[area2]['lng']
    R = 6371  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = math.sin(dlat/2) * math.sin(dlat/2) + math.cos(math.radians(lat1)) \
        * math.cos(math.radians(lat2)) * math.sin(dlng/2) * math.sin(dlng/2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

def clean_crop_name(user_input):
    # 1. Spaces theesesi, first letter capital chestundi (e.g., " oNIon " -> "Onion")
    cleaned = user_input.strip().title()
    
    # 2. Mana ML model ki thelisina crops list theesukuntundi
    valid_crops = list(CROP_MAP.keys())
    
    # 3. Spelling match chestundi (cutoff=0.6 ante 60% spelling match ayina theesukuntundi)
    matches = difflib.get_close_matches(cleaned, valid_crops, n=1, cutoff=0.6)
    
    if matches:
        return matches[0] # Exact ML crop name isthundi
    return cleaned # Okavela kotha crop ayithe user ichinde isthundi

# --- AI Price Prediction Model ---

CROP_MAP = {
    "Tomato": 0, "Potato": 1, "Onion": 2, "Chillies": 3, 
    "Carrot": 4, "Rice": 5, "Beans": 6, "Capsicum": 7, 
    "Cabbage": 8, "Cauliflower": 9, "Beetroot": 10, "Spinach": 11}

@st.cache_resource
def train_pricing_model():
    try:
        # CSV load chestunnam
        df = pd.read_csv("farmlink_dataset.csv")
        
        # Text crop name ni number (Crop_Code) ga marchadam
        df['Crop_Code'] = df['Crop'].map(CROP_MAP)
        
        # ML Model ki kavalsina Features inka Target
        X = df[['Crop_Code', 'Base_Price', 'Distance_km', 'Quantity_kg', 'Days_Since_Harvest']].values
        y = df['Fair_Price'].values
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, y)
        return model
    except FileNotFoundError:
        st.error("CSV file dhorakaledu! Mundu 'generate_data.py' run chey.")
        return None

price_predictor = train_pricing_model()

def get_fair_price(crop_name, base_price, distance, qty, days):
    if price_predictor is None: return base_price
    
    crop_code = CROP_MAP.get(crop_name.capitalize(), 0) # Default ga 0 theesukuntundi lekapothe
    predicted = price_predictor.predict([[crop_code, base_price, distance, qty, days]])
    return round(predicted[0], 1)

def get_processed_stock(search_term, sort_by):
    stock_df = pd.DataFrame(st.session_state.stock)
    if stock_df.empty:
        return stock_df
    
    # Filter qty > 0
    stock_df = stock_df[stock_df['qty'] > 0]
    
    # Calculate Distances
    stock_df['distance'] = stock_df['area'].apply(lambda x: calculate_distance(st.session_state.current_area, x))
    
    # Search Filter
    if search_term:
        term = search_term.lower()
        stock_df = stock_df[stock_df['crop'].str.lower().str.contains(term) | stock_df['farmer'].str.lower().str.contains(term)]
    
    # Sorting
    if sort_by == "Nearest first":
        stock_df = stock_df.sort_values(by=['distance', 'price'])
    elif sort_by == "Lowest price":
        stock_df = stock_df.sort_values(by=['price', 'distance'])
    elif sort_by == "Most stock":
        stock_df = stock_df.sort_values(by='qty', ascending=False)
        
    return stock_df

# --- Sidebar Layout ---
with st.sidebar:
    st.markdown("### 🌾 FarmLink Local\n*Direct farmer to buyer*")
    st.session_state.role = st.radio("Choose App Role", ["Buyer", "Farmer"], horizontal=True)
    
    st.markdown("---")
    st.markdown("**Today's Metrics**")
    
    current_stock_df = get_processed_stock("", "Nearest first")
    total_qty = current_stock_df['qty'].sum() if not current_stock_df.empty else 0
    total_farmers = current_stock_df['farmer'].nunique() if 'farmer' in current_stock_df.columns else 0
    avg_dist = current_stock_df['distance'].mean() if not current_stock_df.empty else 0
    
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Nearby Stock", f"{int(total_qty)} kg")
    col_s2.metric("Farmers Online", total_farmers)
    st.metric("Avg Distance", f"{avg_dist:.1f} km")
    
    st.markdown("---")
    st.markdown("**How it works**\n1. Farmer posts stock.\n2. Nearest buyers see it.\n3. Buyer orders directly.")

# --- Main Interface: BUYER ROLE ---
if st.session_state.role == "Buyer":
    st.title("Buy fresh food from nearby farmers.")
    st.write("Find local produce by distance, stock, and price. Orders are matched to the closest farmer first so money stays in the community.")
    
    # Filters
    st.markdown("### Filters")
    f_col1, f_col2, f_col3 = st.columns(3)
    search_term = f_col1.text_input("Search crop", placeholder="Tomato, rice, spinach")
    st.session_state.current_area = f_col2.selectbox("Your Area", list(AREAS.keys()), index=list(AREAS.keys()).index(st.session_state.current_area))
    sort_by = f_col3.selectbox("Sort", ["Nearest first", "Lowest price", "Most stock"])
    
    # Main Layout
    main_col, aside_col = st.columns([2, 1])
    
    stock_df = get_processed_stock(search_term, sort_by)
    
    with main_col:
        st.subheader("Nearby Stock")
        if stock_df.empty:
            st.info("No matching stock nearby.")
        else:
            for _, row in stock_df.iterrows():
                with st.container(border=True):
                    col1, col2, col3 = st.columns([3, 2, 2])
                    with col1:
                        st.markdown(f"**{row['crop']}** from {row['farmer']}")
                        st.caption(f"{row['area']} | {row['notes']}")
                    with col2:
                        st.markdown(f"#### ₹{row['price']} /kg")
                        st.markdown(f"<span class='badge'>📍 {row['distance']:.1f} km away</span>", unsafe_allow_html=True)
                    with col3:
                        st.markdown(f"<span class='badge'>📦 {row['qty']} kg left</span>", unsafe_allow_html=True)
                        with st.expander("Order Direct"):
                            with st.form(key=f"order_form_{row['id']}"):
                                order_qty = st.number_input("Quantity (kg)", min_value=1, max_value=int(row['qty']), value=min(5, int(row['qty'])))
                                buyer_name = st.text_input("Your Name")
                                method = st.radio("Collection", ["Pickup", "Local delivery"], horizontal=True)
                                submit = st.form_submit_button("Confirm Order")
                                
                                if submit:
                                    # Process Order
                                    for item in st.session_state.stock:
                                        if item['id'] == row['id']:
                                            item['qty'] -= order_qty
                                            break
                                    
                                    st.session_state.orders.insert(0, {
                                        "crop": row['crop'], "farmer": row['farmer'], "qty": order_qty,
                                        "total": order_qty * row['price'], "buyer": buyer_name, "method": method,
                                        "distance": row['distance']
                                    })
                                    st.toast(f"✅ Ordered {order_qty}kg of {row['crop']} from {row['farmer']}")
                                    st.rerun()

    with aside_col:
        st.subheader("Best Match")
        if not stock_df.empty:
            best = stock_df.iloc[0]
            with st.container(border=True):
                st.markdown("🎯 **Nearest Farmer**")
                st.markdown(f"**{best['farmer']}**")
                st.markdown(f"₹{best['price']}/kg | {best['distance']:.1f} km away")
                st.caption(f"{best['qty']} kg {best['crop']} available")
        else:
            st.info("Choose a crop to see the closest farmer.")
            
        st.subheader("Recent Orders")
        if not st.session_state.orders:
            st.caption("Orders will appear here.")
        else:
            for ord_data in st.session_state.orders[:5]:  # Show top 5
                with st.container(border=True):
                    st.markdown(f"**{ord_data['qty']}kg {ord_data['crop']}** (₹{ord_data['total']})")
                    st.caption(f"By {ord_data['buyer']} via {ord_data['method']} • {ord_data['distance']:.1f} km")

# --- Main Interface: FARMER ROLE ---
elif st.session_state.role == "Farmer":
    st.title("Post stock directly for nearby buyers.")
    st.write("List crop quantity and your price. Local consumers see your farm ranked by distance, without vendor markup.")
    
    main_col, aside_col = st.columns([2, 1])

    
    with main_col:
            st.subheader("Post New Stock")
            
            # Base market prices (Current Fair Prices)
            base_prices = {
                "Tomato": 30, "Potato": 25, "Onion": 35, "Chillies": 60, 
                "Carrot": 50, "Rice": 45, "Beans": 40, "Capsicum": 55, 
                "Cabbage": 20, "Cauliflower": 25, "Beetroot": 35, "Spinach": 29}
            
            # st.form theesesi st.container pettam so real-time updates vasthayi
            with st.container(border=True):
                col1, col2 = st.columns(2)
                f_name = col1.text_input("Farmer Name") 
                f_area = col2.selectbox("Area", list(AREAS.keys()))
                f_crop_input = col1.text_input("Crop Name (e.g., Tomato, Potato)") 
                f_crop = clean_crop_name(f_crop_input) # <--- AI KI PELLE MUNDU CLEAN CHESTUNNAM
                f_qty = col2.number_input("Quantity (kg)", min_value=1, step=1)
                
                f_harvest = col1.date_input("Harvest Date")
                f_notes = col2.text_input("Notes (e.g., Organic)")
                
                # Default price variable (AI suggest cheyakapothe)
                f_price = 0
                
                # ==========================================
                # DYNAMIC AI POP-UP LOGIC
                # Crop name enter chesthene idhi kanipisthundi
                # ==========================================
                if f_crop.strip():
                    st.markdown("---")
                    st.caption("✨ AI Pricing Engine Active")
                    
                    today = datetime.now().date()
                    days_old = max(0, (today - f_harvest).days)
                    
                    dist_from_center = calculate_distance("MVP Colony", f_area)
                    b_price = base_prices.get(f_crop.capitalize(), 25)
                    
                    ai_fair_price = get_fair_price(f_crop, b_price, dist_from_center, f_qty, days_old)
                    
                    # Pop-up message style
                    st.success(f"💡 **AI Suggested Fair Price: ₹{ai_fair_price} /kg**")
                    st.caption(f"Calculated for {f_qty}kg {f_crop} ({days_old} days old, {dist_from_center:.1f}km away)")
                    
                    f_price = st.number_input("Your Final Price per kg (₹)", min_value=1, value=int(ai_fair_price), step=1)
                    st.markdown("---")
                else:
                    # Crop name enter cheyakapothe just normal input chupistham
                    f_price = st.number_input("Your Final Price per kg (₹)", min_value=1, step=1)
                
                # form_submit_button theesesi normal st.button pettam
                submitted = st.button("Publish Stock")
                
                if submitted:
                    if not f_name.strip() or not f_crop.strip():
                        st.error("Please enter both Farmer Name and Crop Name!")
                    else:
                        new_item = {
                            "id": len(st.session_state.stock) + 1,
                            "farmer": f_name, "crop": f_crop, "qty": f_qty, "price": f_price,
                            "area": f_area, "harvest": f_harvest.strftime("%Y-%m-%d"), "notes": f_notes
                        }
                        st.session_state.stock.insert(0, new_item)
                        st.toast(f"✅ {f_crop} published successfully at ₹{f_price}/kg!")
                        st.rerun()
                
    with aside_col:
        st.subheader("Your Live Inventory")
        stock_df = pd.DataFrame(st.session_state.stock)
        if not stock_df.empty:
            for idx, item in enumerate(st.session_state.stock):
                if item['qty'] > 0:
                    with st.container(border=True):
                        st.markdown(f"**{item['crop']}**")
                        st.markdown(f"{item['qty']} kg left | ₹{item['price']}/kg")
                        if st.button(f"Mark Sold Out", key=f"sold_out_{item['id']}"):
                            st.session_state.stock[idx]['qty'] = 0
                            st.toast(f"{item['crop']} marked as sold out.")
                            st.rerun()
        else:
            st.info("No active inventory.")

# --------- Chat---------

st.markdown("---")
st.subheader("🤖 FarmLink AI Assistant")
st.caption("Ask me about optimal crop prices, local markets, or available stock in the app!")

# Chat interface container
chat_container = st.container(height=300, border=True)

# Display previous chats
for msg in st.session_state.chat_history:
    with chat_container.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Input
if prompt := st.chat_input("E.g., What is the fair price for Tomatoes in Madhurawada today?"):
    # Add user message to UI and history
    with chat_container.chat_message("user"):
        st.markdown(prompt)
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    # 1. Fetch LIVE data from our app's session state
    live_stock_data = "LIVE INVENTORY IN THE APP RIGHT NOW:\n"
    active_stock = [item for item in st.session_state.stock if item['qty'] > 0]
    
    if active_stock:
        for item in active_stock:
            live_stock_data += f"- {item['crop']}: {item['qty']}kg available at {item['area']} by {item['farmer']} for ₹{item['price']}/kg.\n"
    else:
        live_stock_data += "- No stock is currently available in the app.\n"

    # Connect to Groq AI
    try:
        llm = ChatGroq(
            api_key=st.secrets["GROQ_API_KEY"], 
            model_name="llama-3.1-8b-instant" 
        )
        
        # 2. Inject the live data into the System Prompt
        system_prompt = SystemMessage(
            content=f"""You are FarmLink AI, an expert agriculture assistant in Visakhapatnam. 
            
            YOUR JOB:
            Answer questions ONLY based on the Live Inventory Data and FarmLink App Usage Guide provided below. 
            
            LIVE INVENTORY:
            {live_stock_data}
            
            FARMLINK APP USAGE GUIDE:
            - How to buy a crop: Switch to the 'Buyer' role in the sidebar, search or filter the nearby stock, and click 'Order Direct' on a listing to purchase directly from the farmer.
            - How to publish/post a stock: Switch to the 'Farmer' role in the sidebar, fill out the 'Post New Stock' form (Name, Area, Crop, Qty, Price), and click 'Publish Stock'.
            - How to update inventory: Farmers can mark items as 'Sold Out' from their Live Inventory panel.
            
            CRITICAL RULES:
            1. ALWAYS use the LIVE INVENTORY data from the app to answer any questions about crop availability, prices, or farmer details. Do NOT make up any information.
            2. UNAVAILABILITY: If a user asks about a crop that is NOT in the Live Inventory, you MUST clearly state that it is "not available".
            3. SCOPE: You MUST ONLY answer questions related to the Live Inventory, crop prices, local markets, and how to use the FarmLink app.
            4. OUT OF SCOPE: If the user asks about ANYTHING else (e.g., coding, movies, general knowledge), politely refuse using this exact sentence: 'I am FarmLink AI. I can only help you with the FarmLink app, crop prices, and live inventory.'
            5. Keep your answers concise, friendly, and helpful."""
        )
        
        # Build message history for the AI
        messages = [system_prompt]
        for m in st.session_state.chat_history[-5:]:
            if m["role"] == "user":
                messages.append(HumanMessage(content=m["content"]))
            else:
                messages.append(SystemMessage(content=m["content"]))
                
        # Get AI Response
        with chat_container.chat_message("assistant"):
            with st.spinner("Checking live data..."):
                response = llm.invoke(messages)
                st.markdown(response.content)
                
        # Save AI response to history
        st.session_state.chat_history.append({"role": "assistant", "content": response.content})
        
    except Exception as e:
        with chat_container.chat_message("assistant"):
            st.error(f"AI Error: {e}. Please check your API key.")