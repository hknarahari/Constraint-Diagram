import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sizing_solver import AircraftParameters, LevelFlightCase, SustainedTurnCase, AccelerationCase, TakeoffCase, LandingCase, ClimbCase, ServiceCeilingCase, TurnRateCase, SizingSolver

def run_sizing_analysis():
    # 1. Initialize Aircraft Parameters from JSON file
    config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aircraft_params.json")
    
    if not os.path.exists(config_file):
        # Create a default configuration file if it doesn't exist
        default_params = {
            "mass_kg": 10000.0,
            "aspect_ratio": 2.0,
            "efficiency": 0.8,
            "cd0_sub": 0.016,
            "k_sub": 0.16,
            "cd0_sup": 0.035,
            "k_sup": 0.4,
            "cl_max_to": 2.2,
            "s_g_m": 900.0,
            "beta_acc": 0.8,
            "maximum_thrust_N": 150000.0
        }
        with open(config_file, 'w') as f:
            json.dump(default_params, f, indent=4)
        print(f"Created default configuration file at: {config_file}")
        
    params = AircraftParameters.from_json(config_file)
    
    # 
    
    # Define sizing cases for Corrected Mode (matching intended design requirements)
    cases_corrected = [
        LevelFlightCase("Case 1: Cruise (M=1.3 at 9k m)", altitude_m=9000.0, mach=1.3, load_factor=1.0, beta=0.78),
        LevelFlightCase("Case 2: Dash (M=1.6 at 11k m)", altitude_m=11000.0, mach=1.6, load_factor=1.0, beta=0.78),
        SustainedTurnCase("Case 3: Turn (5g, M=0.6 at 6k m)", altitude_m=5000.0, mach=0.6, load_factor=5.0, beta=0.78),
        AccelerationCase("Case 4: Accel (M=0.8-1.2 at 6k m)", altitude_m=6000.0, m1=0.8, m2=1.2, dt_s=40.0, load_factor=1.0, beta=0.78),
        TakeoffCase("Case 5: Takeoff (S_G=900m)", altitude_m=0.0, load_factor=1.0, beta=0.78),
        ClimbCase("Case 6: Climb (ROC=150m/s at sl )", altitude_m=0.0, roc_m_s=150.0, load_factor=1.0, beta=1.0),
        LandingCase("Case 7: Landing/Approach", altitude_m=0.0, mach=None, cl_max_landing=2.8, approach_factor=1.3, climb_grad=0.03, load_factor=1.0, beta=0.78),
        ServiceCeilingCase("Case 8: Service Ceiling (0.5 m/s at 15 km)", altitude_m=15000.0, roc_m_s=0.5, load_factor=1.0, beta=0.78),
        TurnRateCase("Case 9: Turn Rate (15 deg/s, M=0.5 at 6k m)", altitude_m=6000.0, mach=0.5, turn_rate_deg_s=15.0, ps_m_s=0.0, cl_max=2.5, beta=0.78)
    ]
    
    # 3. Setup Wing Loading range
    # From 1500 to 3800 Pa in steps of 100
    ws_range = np.arange(1500.0, 5000.0, 100.0)
    
    # 4. Initialize Sizing Solvers
  
    solver_corr = SizingSolver(params, cases_corrected)
    
    # 5. Solve in both modes
   
    results_corrected = solver_corr.solve(ws_range)
    
  
    critical_tw_corrected = solver_corr.get_design_point(ws_range, results_corrected)
    
    # 6. Save directory configuration
    output_dir = os.path.dirname(os.path.abspath(__file__))
    
    
    # Plot Corrected Mode
    # Pick the design point from the minimum of the critical boundary curve
    min_idx = np.nanargmin(critical_tw_corrected)
    design_ws = ws_range[min_idx]
    design_tw = critical_tw_corrected[min_idx]
    
    # Calculate Maximum Available T/W limit from the maximum thrust parameter
    available_tw = params.maximum_thrust_N / (params.mass * params.g)

    solver_corr.plot_diagram(
        ws_range, results_corrected, critical_tw_corrected,
        design_ws=design_ws, design_tw=round(design_tw, 3),
        available_tw=available_tw,
        save_path=os.path.join(output_dir, "constraint_diagram_corrected.png")
    )
    
    # 7. Print Sizing Comparison Report
    print("=" * 90)
    print(" AIRCRAFT SIZING CONSTRAINT ANALYSIS REPORT (T/W vs W/S)")
    print("=" * 90)
    print(f"{'W/S (Pa)':<10} |  {'Critical T/W':<25}")
    print("-" * 90)
    for i, ws in enumerate(ws_range):
        print(f"{ws:<10.1f} | {critical_tw_corrected[i]:<25.4f}")
        
    print("\n" + "=" * 90)
    print(f" CASE-BY-CASE COMPARISON AT DESIGN POINT W/S = {design_ws:.0f} Pa")
    print("=" * 90)
    print(f"{'Case Name':<40} |  {'T/W at Design W/S':<18} | {'Difference':<15}")
    print("-" * 90)
    
    for case_corr in cases_corrected:
        ws_val_ss = design_ws
        tw_corr = case_corr.calculate_tw(np.array([ws_val_ss]), params)[0]
        diff = design_tw - tw_corr
        print(f"{case_corr.name:<40} | {tw_corr:<18.4f} | {diff:<15.4f}")
    
    # 8. Sizing Calculations (Tail Part)
    print("\n" + "=" * 90)
    print(f" DESIGN POINT GEOMETRY & TAIL SIZING (W/S = {design_ws:.0f} Pa)")
    print("=" * 90)
    
    print(f"Maximum Thrust (from JSON):     {params.maximum_thrust_N / 1000.0:.3f} kN")
    print(f"Max Available T/W (Constraint): {available_tw:.3f}")
    
    design_points = [
        ("Corrected Mode (Required)", design_ws, design_tw)
    ]
    
    for label, ws_design, d_tw in design_points:
        S = (params.mass * params.g) / ws_design
        T_sl_kN = d_tw * params.mass * params.g / 1000.0
        b = np.sqrt(S * params.AR)
        c_mac = S / b
        
        # Tail volume coefficients
        V_h = 0.4
        V_v = 0.07
        l_t = 9.0  # Tail arm (m)
        
        S_HT = V_h * S * c_mac / l_t
        S_VT = V_v * S * b / l_t
        
        print(f"\n--- {label} ---")
        print(f"  Thrust-to-Weight Ratio (T/W): {d_tw:.3f}")
        print(f"  Wing Loading (W/S):           {ws_design:.0f} N/m²")
        print(f"  Wing Area (S):                {S:.3f} m²")
        print(f"  Sea-Level Thrust (T):         {T_sl_kN:.3f} kN")
        print(f"  Wing Span (b):                {b:.3f} m")
        print(f"  Mean Aerodynamic Chord (MAC): {c_mac:.3f} m")
        print(f"  Horizontal Tail Area (S_HT):  {S_HT:.3f} m²  (V_H = {V_h}, l_t = {l_t} m)")
        print(f"  Vertical Tail Area (S_VT):    {S_VT:.3f} m²  (V_V = {V_v}, l_t = {l_t} m)")
        
    print("=" * 90)

if __name__ == "__main__":
    run_sizing_analysis()
