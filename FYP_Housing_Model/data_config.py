import sqlite3
import pandas as pd
import streamlit as st

DB_FILE = "johor_housing.db"

def init_db():
    """Initializes the relational database for Johor housing data aligned with RMBJ tiers."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    # 1. Create Mukim Spatial Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS mukim_demographics (
        Mukim TEXT PRIMARY KEY, Archetype TEXT, Lat REAL, Lon REAL,
        Land_Price REAL, Accessibility REAL, Max_Acres INTEGER, PLANMalaysia_GBI INTEGER
    )""")
    
    # 2. Create Product Criteria Table (Johor System Integrated)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS housing_products (
        Product_ID TEXT PRIMARY KEY, Segment TEXT, Target_Income REAL,
        Density_Per_Acre INTEGER, Base_Cost REAL, Selling_Price REAL, Margin REAL
    )""")
    
    # 3. Create Monte Carlo Simulation Logs Table (Required for app.py dashboard)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS monte_carlo_logs (
        Run_ID INTEGER PRIMARY KEY AUTOINCREMENT,
        Iteration INTEGER, Status TEXT, Inflation REAL,
        Income REAL, Total_Units_Built INTEGER, State_Cost REAL
    )""")
    
    # Seed Data if empty
    cursor.execute("SELECT COUNT(*) FROM mukim_demographics")
    if cursor.fetchone()[0] == 0:
        
        # Johor Spatial and Demographic Base Data
        df_loc = pd.DataFrame({
            "Mukim": ["Johor Bahru", "Tebrau", "Plentong", "Pulai", "Sungai Tiram", 
                      "Senai", "Kulai", "Sedenak", "Jelutong", "Tanjung Kupang"],
            "Archetype": ["Urban Core", "Urban Fringe", "Urban Fringe", "Urban Fringe", "Rural/Agri",
                          "Industrial/Transit", "Suburban", "Rural/Agri", "Rural/Agri", "Coastal/Port"],
            "Lat": [1.4927, 1.5646, 1.5333, 1.5500, 1.5833, 1.5946, 1.6636, 1.7167, 1.6333, 1.3833],
            "Lon": [103.7414, 103.7760, 103.8167, 103.5833, 103.9000, 103.6420, 103.6022, 103.5333, 103.8667, 103.5833],
            "Land_Price": [150, 90, 85, 75, 40, 65, 55, 30, 35, 50],
            "Accessibility": [0.95, 0.85, 0.80, 0.75, 0.40, 0.80, 0.70, 0.30, 0.35, 0.65],
            "Max_Acres": [150, 200, 250, 300, 150, 200, 150, 100, 150, 100],
            "PLANMalaysia_GBI": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        })
        df_loc.to_sql("mukim_demographics", conn, if_exists="append", index=False)
        
        # Overhauled Johor System (RMBJ) Product Categories
        df_prod = pd.DataFrame({
            "Product_ID": ["RMBJ_A", "RMBJ_B", "RMBJ_C", "RMBJ_D", "FreeMarket_Apt", "FreeMarket_Ter"],
            "Segment": ["B40", "B40/M40", "M40", "M40+", "Free Market", "Free Market"],
            "Target_Income": [4000, 6000, 8000, 10000, 0, 0], 
            "Density_Per_Acre": [80, 60, 20, 15, 60, 12],
            "Base_Cost": [100000, 120000, 160000, 200000, 220000, 280000],
            "Selling_Price": [42000, 80000, 150000, 250000, 450000, 600000]
        })
        
        df_prod["Margin"] = df_prod["Selling_Price"] - df_prod["Base_Cost"]
        df_prod.to_sql("housing_products", conn, if_exists="append", index=False)
        
    conn.commit()
    conn.close()

@st.cache_data
def load_market_data():
    """Loads the spatial and pricing tables into memory for the PuLP optimizer and Streamlit."""
    init_db()
    conn = sqlite3.connect(DB_FILE)
    df_loc = pd.read_sql_query("SELECT * FROM mukim_demographics", conn)
    df_prod = pd.read_sql_query("SELECT * FROM housing_products", conn)
    conn.close()
    return df_loc, df_prod

if __name__ == "__main__":
    init_db()
    print("Johor System DB Initialized.")