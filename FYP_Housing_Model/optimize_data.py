import pulp
import pandas as pd
import numpy as np

def run_mukim_optimization(df_loc, df_prod_mod, budget_cap, bumi_quota=0.40, acc_weight=0.3):
    model = pulp.LpProblem("Johor_Housing_Allocation", pulp.LpMaximize)
    mukims = df_loc["Mukim"].tolist()
    prods = df_prod_mod["Product_ID"].tolist()
    statuses = ["Bumi", "Non_Bumi"]
    
    x = pulp.LpVariable.dicts("Units", [(m, p, s) for m in mukims for p in prods for s in statuses], lowBound=0, cat='Integer')
    
    # 💥 UPDATED: Objective function now uses dynamic accessibility weight vs yield weight
    yield_weight = 1.0 - acc_weight
    model += pulp.lpSum([
        x[(m, p, s)] * (yield_weight + acc_weight * df_loc.loc[df_loc["Mukim"] == m, "Accessibility"].values[0]) 
        for m in mukims for p in prods for s in statuses if "RMBJ" in p
    ])
    
    total_subsidy = []
    for m in mukims:
        for p in prods:
            margin = df_prod_mod.loc[df_prod_mod["Product_ID"] == p, "Margin"].values[0]
            if margin < 0:
                total_subsidy.append(pulp.lpSum([x[(m, p, s)] for s in statuses]) * abs(margin))
                
    model += pulp.lpSum(total_subsidy) <= budget_cap, "State_Maximum_Subsidy"
    
    for m in mukims:
        total_units_m = pulp.lpSum([x[(m, p, s)] for p in prods for s in statuses])
        bumi_units_m = pulp.lpSum([x[(m, p, "Bumi")] for p in prods])
        model += bumi_units_m >= bumi_quota * total_units_m, f"Bumi_Quota_Compliance_{m}"

    for m in mukims:
        mukim_margin_terms = []
        for p in prods:
            base_margin = df_prod_mod.loc[df_prod_mod["Product_ID"] == p, "Margin"].values[0]
            selling_price = df_prod_mod.loc[df_prod_mod["Product_ID"] == p, "Selling_Price"].values[0]
            
            if "FreeMarket" in p:
                bumi_margin = base_margin - (selling_price * 0.05)
            else:
                bumi_margin = base_margin 
                
            mukim_margin_terms.append(x[(m, p, "Bumi")] * bumi_margin)
            mukim_margin_terms.append(x[(m, p, "Non_Bumi")] * base_margin)
            
        model += pulp.lpSum(mukim_margin_terms) >= 0, f"Financial_Feasibility_{m}"
    
    for m in mukims:
        max_acres = df_loc.loc[df_loc["Mukim"] == m, "Max_Acres"].values[0]
        model += pulp.lpSum([
            x[(m, p, s)] / df_prod_mod.loc[df_prod_mod["Product_ID"] == p, "Density_Per_Acre"].values[0]
            for p in prods for s in statuses
        ]) <= max_acres, f"Zoning_Capacity_{m}"
        
    model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=30, gapRel=0.01))
    
    results = []
    for m in mukims:
        for p in prods:
            val_bumi = pulp.value(x[(m, p, "Bumi")]) or 0
            val_nbumi = pulp.value(x[(m, p, "Non_Bumi")]) or 0
            total_val = val_bumi + val_nbumi
            
            if total_val > 0:
                margin = df_prod_mod.loc[df_prod_mod["Product_ID"] == p, "Margin"].values[0]
                selling_price = df_prod_mod.loc[df_prod_mod["Product_ID"] == p, "Selling_Price"].values[0]
                subsidy = abs(margin) * total_val if margin < 0 else 0
                results.append({
                    "Mukim": m, "Product_ID": p, "Selling_Price": selling_price,
                    "Units": total_val, "Bumi_Units": val_bumi,
                    "Non_Bumi_Units": val_nbumi, "State_Spend": subsidy
                })
                
    if results:
        df_res = pd.DataFrame(results)
    else:
        df_res = pd.DataFrame(columns=["Mukim", "Product_ID", "Selling_Price", "Units", "Bumi_Units", "Non_Bumi_Units", "State_Spend"])
        
    return df_res, pulp.LpStatus[model.status]


# 💥 UPDATED: Exposed inflation parameters
def run_monte_carlo_simulation(df_loc, df_prod_base, budget_cap, iterations=100, bumi_quota=0.40, inf_mean=0.04, inf_std=0.02):
    compiled_results = []
    feasible_runs = 0
    for i in range(1, iterations + 1):
        current_inflation = np.random.normal(inf_mean, inf_std) 
        
        df_prod_sim = df_prod_base.copy()
        df_prod_sim["Base_Cost"] = df_prod_sim["Base_Cost"] * (1 + current_inflation)
        df_prod_sim["Margin"] = df_prod_sim["Selling_Price"] - df_prod_sim["Base_Cost"]
        
        df_res, status = run_mukim_optimization(df_loc, df_prod_sim, budget_cap, bumi_quota)
        
        if status == 'Optimal':
            feasible_runs += 1
            total_units = int(df_res["Units"].sum()) if not df_res.empty else 0
            state_cost = float(df_res["State_Spend"].sum()) if not df_res.empty else 0.0
            
            compiled_results.append({
                "Iteration": i, "Status": "Optimal", "Inflation": current_inflation,
                "Total_Units_Built": total_units, "State_Cost": state_cost
            })
        else:
            compiled_results.append({
                "Iteration": i, "Status": "Infeasible", "Inflation": current_inflation,
                "Total_Units_Built": 0, "State_Cost": 0.0
            })
            
    df_sim_history = pd.DataFrame(compiled_results)
    feasibility_rate = (feasible_runs / iterations) * 100
    return feasibility_rate, df_sim_history


# 💥 UPDATED: Exposed wage growth and volatility parameters
def calculate_overhang_probability(house_price, initial_income, outgoings, years=30, simulations=1000, wage_growth=0.03, wage_vol=0.04, discount_rate=0.04):
    if initial_income <= 0: return 0.0 
    successful_buyers = 0
    
    for _ in range(simulations):
        income = initial_income * 12
        annual_outgoings = outgoings * 12
        cumulative_pv_surplus = 0
        
        for t in range(1, years + 1):
            shock = np.random.normal(wage_growth, wage_vol) 
            income = income * (1 + shock)
            annual_outgoings = annual_outgoings * 1.02 
            
            surplus = income - annual_outgoings
            if surplus > 0:
                discounted_surplus = surplus / ((1 + discount_rate) ** t) 
                cumulative_pv_surplus += discounted_surplus
            
        if cumulative_pv_surplus >= house_price:
            successful_buyers += 1
            
    overhang_prob = 1 - (successful_buyers / simulations)
    return overhang_prob * 100