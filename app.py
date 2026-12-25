import os
import base64
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import gradio as gr

# ------------------------------------------------------------------------------
# STUDENT & ACADEMIC CONTEXT METADATA
# ------------------------------------------------------------------------------
ROLL_NUMBER_1 = "2025-AU-15"
ROLL_NUMBER_2 = "2025-AU-35"
STUDENT_NAME = "Muhammad Moiz Nadeem and Muhammad Talha"

# ------------------------------------------------------------------------------
# 1. VEHICLE DATASET
# ------------------------------------------------------------------------------
VEHICLES_DB = {
    "Baseline Dummy EV": {
        "battery_kwh": 45.0,
        "curb_mass_kg": 1215.0,
        "cd": 0.28,
        "area_m2": 1.98,
        "f_r": 0.012,
        "eta": 0.95,
    },
    "Tesla Model 3 RWD": {
        "battery_kwh": 60.0,
        "curb_mass_kg": 1765.0,
        "cd": 0.219,
        "area_m2": 2.22,
        "f_r": 0.010,
        "eta": 0.96,
    },
    "BYD Atto 3 (60 kWh)": {
        "battery_kwh": 60.5,
        "curb_mass_kg": 1750.0,
        "cd": 0.290,
        "area_m2": 2.42,
        "f_r": 0.012,
        "eta": 0.94,
    },
    "MG4 EV Standard": {
        "battery_kwh": 51.0,
        "curb_mass_kg": 1655.0,
        "cd": 0.270,
        "area_m2": 2.28,
        "f_r": 0.011,
        "eta": 0.95,
    },
    "Hyundai Ioniq 5 LR": {
        "battery_kwh": 77.4,
        "curb_mass_kg": 1985.0,
        "cd": 0.288,
        "area_m2": 2.58,
        "f_r": 0.012,
        "eta": 0.95,
    },
}

MODE_SPEEDS = {
    "Eco": 60.0,
    "Normal": 80.0,
    "Sport": 100.0,
}

def load_image_as_base64(filepath: str, fallback_label: str = "Placeholder") -> str:
    if os.path.exists(filepath):
        try:
            with open(filepath, "rb") as image_file:
                encoded = base64.b64encode(image_file.read()).decode('utf-8')
                return f"data:image/png;base64,{encoded}"
        except Exception:
            pass
    return f"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='80' height='80'><rect width='80' height='80' fill='%23eceff1'/><text x='50%' y='55%' font-family='Arial' font-size='10' fill='%230052cc' text-anchor='middle'>{fallback_label}</text></svg>"

# Load logos from the specified local file paths
logo_left_b64 = load_image_as_base64("Screenshot 2026-12-24 145949.png", "Logo Left")
logo_right_b64 = load_image_as_base64("Screenshot 2026-12-24 145834.png", "Logo Right")

# ------------------------------------------------------------------------------
# 2. CORE PHYSICS ENGINE
# ------------------------------------------------------------------------------
def run_physics_model(
    vehicle_name: str,
    mode: str,
    distance_km: float,
    payload_kg: float,
    wind_mps: float,
    heating_on: bool,
    initial_soc: float,
    min_soc: float,
    max_time_h: float,
    override_speed_kmh: float = None
):
    if vehicle_name not in VEHICLES_DB:
        vehicle_name = "Baseline Dummy EV"
    v_spec = VEHICLES_DB[vehicle_name]

    # Velocity calculations
    speed_kmh = override_speed_kmh if override_speed_kmh is not None else MODE_SPEEDS[mode]
    v_ms = speed_kmh / 3.6

    # Absolute vs Relative Wind Airflow
    # Wind: positive is tailwind (reduces relative speed), negative is headwind
    v_rel = v_ms - wind_mps
    if v_rel < 0:
        v_rel = 0.0 # Clamp relative airspeed to zero to prevent non-physical reverse drag

    # 1. Rolling Resistance (F_r = f_r * m * g)
    total_mass = v_spec["curb_mass_kg"] + payload_kg
    f_roll = v_spec["f_r"] * total_mass * 9.81

    # 2. Aerodynamic Drag (F_aero = 0.5 * rho * cd * A_f * v_rel^2)
    rho = 1.2 # Constant standard air density
    f_aero = 0.5 * rho * v_spec["cd"] * v_spec["area_m2"] * (v_rel ** 2)

    # 3. Battery Power consumption
    aux_pwr = 1000.0 if heating_on else 210.0
    p_bat_w = ((f_roll + f_aero) * v_ms) / v_spec["eta"] + aux_pwr
    p_bat_kw = p_bat_w / 1000.0

    # 4. Trip Metrics
    journey_time_h = distance_km / speed_kmh
    trip_energy_kwh = (p_bat_w * journey_time_h) / 1000.0
    energy_100km = (trip_energy_kwh / distance_km) * 100.0 if distance_km > 0 else 0.0

    # 5. SOC and Ranges
    cap_kwh = v_spec["battery_kwh"]
    avail_energy_kwh = cap_kwh * (initial_soc / 100.0)
    final_soc = initial_soc - (trip_energy_kwh / cap_kwh) * 100.0

    est_range_km = (avail_energy_kwh / energy_100km) * 100.0 if energy_100km > 0 else 0.0

    usable_energy = cap_kwh * max(0.0, (initial_soc - min_soc)) / 100.0
    usable_range_km = (usable_energy / energy_100km) * 100.0 if energy_100km > 0 else 0.0

    # Constraints evaluation
    soc_ok = final_soc >= min_soc
    time_ok = journey_time_h <= max_time_h
    feasible = soc_ok and time_ok

    return {
        "vehicle_name": vehicle_name,
        "speed_kmh": speed_kmh,
        "f_roll_n": f_roll,
        "f_aero_n": f_aero,
        "p_bat_kw": p_bat_kw,
        "trip_energy_kwh": trip_energy_kwh,
        "energy_100km": energy_100km,
        "final_soc": max(0.0, final_soc),
        "final_soc_raw": final_soc,
        "est_range_km": est_range_km,
        "usable_range_km": usable_range_km,
        "journey_time_h": journey_time_h,
        "feasible": feasible,
        "soc_ok": soc_ok,
        "time_ok": time_ok
    }

# ------------------------------------------------------------------------------
# 3. INTERACTIVE PLOTS GENERATION
# ------------------------------------------------------------------------------
def build_plotly_visualizations(res_sel, res_comp, inputs):
    v_name = inputs["v_name"]
    comp_name = inputs["comp_name"]
    dist = inputs["dist"]
    payload = inputs["payload"]
    wind = inputs["wind"]
    heating = inputs["heating"]
    init_soc = inputs["init_soc"]
    m_soc = inputs["min_soc"]
    m_time = inputs["max_time"]

    speeds = np.linspace(40, 130, 40)
    e_curve, r_curve = [], []
    comp_e_curve, comp_r_curve = [], []

    for s in speeds:
        r1 = run_physics_model(v_name, "Normal", dist, payload, wind, heating, init_soc, m_soc, m_time, override_speed_kmh=s)
        r2 = run_physics_model(comp_name, "Normal", dist, payload, wind, heating, init_soc, m_soc, m_time, override_speed_kmh=s)
        e_curve.append(r1["energy_100km"])
        r_curve.append(r1["usable_range_km"])
        comp_e_curve.append(r2["energy_100km"])
        comp_r_curve.append(r2["usable_range_km"])

    # Initialize Figure Subplots Grid
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "🔋 Consumption Curves vs Speed",
            "🚗 Usable Driving Range vs Speed",
            "📈 State of Charge (SOC) over Distance",
            "⚡ Speed Modes Grouped Comparison"
        ),
        vertical_spacing=0.15,
        horizontal_spacing=0.1
    )

    theme_color = "#1a73e8"
    comp_color = "#e37400"
    text_color = "#111111"

    # Chart 1: Energy vs Speed
    fig.add_trace(go.Scatter(x=speeds, y=e_curve, name=f"{v_name}", line=dict(color=theme_color, width=3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=speeds, y=comp_e_curve, name=f"{comp_name}", line=dict(color=comp_color, width=2, dash='dash')), row=1, col=1)
    fig.add_trace(go.Scatter(x=[res_sel["speed_kmh"]], y=[res_sel["energy_100km"]], name="Current Point", marker=dict(color='red', size=10)), row=1, col=1)

    # Chart 2: Usable Range vs Speed
    fig.add_trace(go.Scatter(x=speeds, y=r_curve, name=f"{v_name} Usable Range", line=dict(color="#00E676", width=3), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=speeds, y=comp_r_curve, name=f"{comp_name} Usable Range", line=dict(color="#FF9100", width=2, dash='dash'), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=[speeds[0], speeds[-1]], y=[dist, dist], name="Target Distance", line=dict(color='orange', dash='dot')), row=1, col=2)

    # Chart 3: SOC vs Distance
    dist_array = np.linspace(0, dist, 50)
    soc_curve = [init_soc - (res_sel["energy_100km"] * d / 100 / VEHICLES_DB[v_name]["battery_kwh"]) * 100.0 for d in dist_array]
    comp_soc_curve = [init_soc - (res_comp["energy_100km"] * d / 100 / VEHICLES_DB[comp_name]["battery_kwh"]) * 100.0 for d in dist_array]

    fig.add_trace(go.Scatter(x=dist_array, y=soc_curve, name=f"{v_name} SOC", line=dict(color=theme_color, width=3), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=dist_array, y=comp_soc_curve, name=f"{comp_name} SOC", line=dict(color=comp_color, width=2, dash='dash'), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=[0, dist], y=[m_soc, m_soc], name="Min SOC Limit", line=dict(color='red', dash='dot')), row=2, col=1)

    # Chart 4: Grouped Modes Comparison
    modes = ["Eco", "Normal", "Sport"]
    m_energies = []
    m_socs = []
    for m in modes:
        out = run_physics_model(v_name, m, dist, payload, wind, heating, init_soc, m_soc, m_time)
        m_energies.append(out["trip_energy_kwh"])
        m_socs.append(out["final_soc"])

    fig.add_trace(go.Bar(x=modes, y=m_energies, name="Trip Energy (kWh)", marker_color="#2979FF"), row=2, col=2)
    fig.add_trace(go.Bar(x=modes, y=m_socs, name="Arrival SOC (%)", marker_color="#00E676"), row=2, col=2)

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f7f9fa",
        font=dict(color=text_color, family="Arial, sans-serif"),
        margin=dict(l=40, r=40, t=80, b=40),
        height=750,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

# ------------------------------------------------------------------------------
# 4. CONTROLLER / GRADIO GLUE
# ------------------------------------------------------------------------------
def handle_engine(v_name, comp_name, mode, dist, payload, wind, heating, init_soc, min_soc, max_time):
    inputs = {
        "v_name": v_name, "comp_name": comp_name, "mode": mode, "dist": dist,
        "payload": payload, "wind": wind, "heating": heating,
        "init_soc": init_soc, "min_soc": min_soc, "max_time": max_time
    }

    # Core calculations
    res_sel = run_physics_model(v_name, mode, dist, payload, wind, heating, init_soc, min_soc, max_time)
    res_comp = run_physics_model(comp_name, mode, dist, payload, wind, heating, init_soc, min_soc, max_time)

    # Readouts generation
    v_specs = VEHICLES_DB[v_name]
    v_readout = f"🔋 **Capacity:** {v_specs['battery_kwh']} kWh | ⚖️ **Curb Mass:** {v_specs['curb_mass_kg']} kg | 📐 **C_d:** {v_specs['cd']} | 🌬️ **Frontal Area:** {v_specs['area_m2']} m²"

    # Results cards (HTML markup)
    badge_color = "#4CAF50" if res_sel["feasible"] else "#F44336"
    badge_text = "FEASIBLE TRIP" if res_sel["feasible"] else "NON-FEASIBLE TRIP"
    reason_str = "" if res_sel["feasible" ] else ("⚠️ Failures: " + ("" if res_sel["soc_ok"] else "[Insufficient Charge] ") + ("" if res_sel["time_ok"] else "[Exceeded Time Limit]"))

    badge_html = f"""
    <div style='background-color: #f7f9fa; padding: 15px; border-radius: 8px; border-left: 6px solid {badge_color}; margin-bottom: 20px; color: #111111;'>
        <span style='color: {badge_color}; font-weight: bold; font-size: 1.3em;'>{badge_text}</span><br>
        <span style='color: #111111; font-size: 0.95em;'>{reason_str if not res_sel['feasible'] else 'All performance and energy safety thresholds have been successfully met.'}</span>
    </div>
    """

    metrics_data = [
        ["Rolling Resistance Force (Fr)", f"{-res_sel['f_roll_n'] if res_sel['f_roll_n'] < 0 else res_sel['f_roll_n']:.1f} N", "Power Transmission Losses factored"],
        ["Aerodynamic Drag Force (Faero)", f"{res_sel['f_aero_n']:.1f} N", "Computed under relative dynamic wind flow"],
        ["Battery Discharge Power Output", f"{res_sel['p_bat_kw']:.2f} kW", "Auxiliary HVAC draws aggregated"],
        ["Efficiency Consumption Metrics", f"{res_sel['energy_100km']:.2f} kWh/100 km", "Motorway driving representation"],
        ["Total Projected Trip Energy Required", f"{res_sel['trip_energy_kwh']:.2f} kWh", f"Percentage of pack: {((res_sel['trip_energy_kwh']/v_specs['battery_kwh'])*100):.1f}%"],
        ["Range Estimation (Target: 0% SOC)", f"{res_sel['est_range_km']:.1f} km", "Assumes consistent motorway speed"],
        ["Safety Range Output (Target: Min SOC)", f"{res_sel['usable_range_km']:.1f} km", f"Range remaining before safety limit ({min_soc}%)"],
        ["Total Travel Time Projection", f"{res_sel['journey_time_h']:.2f} hrs", f"Max allowed timeline constraint: {max_time} hrs"],
        ["Projected Battery Arrival SOC", f"{res_sel['final_soc_raw']:.1f} %", f"Minimum benchmark allowed: {min_soc}%"],
    ]
    metrics_df = pd.DataFrame(metrics_data, columns=["Engineering Performance Parameter", "Calculated Metric", "Notes / Constraints Verification"])

    # Section D Scenario Analysis Evaluator Matrix
    modes = ["Eco", "Normal", "Sport"]
    scenarios = []
    for m in modes:
        # Scenario 1: Calm conditions (W = 0)
        r_calm = run_physics_model(v_name, m, dist, payload, 0.0, heating, init_soc, min_soc, max_time)
        scenarios.append({
            "Mode Setting": m,
            "Wind Profile": "No Wind (0 m/s)",
            "Speed": f"{r_calm['speed_kmh']:.0f} km/h",
            "Cons. (kWh/100km)": f"{r_calm['energy_100km']:.1f}",
            "Trip Energy (kWh)": f"{r_calm['trip_energy_kwh']:.1f}",
            "Final SOC": f"{r_calm['final_soc_raw']:.1f}%",
            "Feasible?": "✅ Pass" if r_calm["feasible"] else "❌ Fail"
        })
        # Scenario 2: Active wind conditions
        r_active = run_physics_model(v_name, m, dist, payload, wind, heating, init_soc, min_soc, max_time)
        scenarios.append({
            "Mode Setting": m,
            "Wind Profile": f"Active Wind ({wind:.1f} m/s)",
            "Speed": f"{r_active['speed_kmh']:.0f} km/h",
            "Cons. (kWh/100km)": f"{r_active['energy_100km']:.1f}",
            "Trip Energy (kWh)": f"{r_active['trip_energy_kwh']:.1f}",
            "Final SOC": f"{r_active['final_soc_raw']:.1f}%",
            "Feasible?": "✅ Pass" if r_active["feasible"] else "❌ Fail"
        })

    scenarios_df = pd.DataFrame(scenarios)

    # Generate Engineering Strategy Recommendation
    feasible_scenarios = [s for s in scenarios if "Pass" in s["Feasible?"]]
    if feasible_scenarios:
        # Sort by lowest energy usage (trip energy converted to float for sorting)
        feasible_scenarios.sort(key=lambda x: float(x["Trip Energy (kWh)"]))
        best = feasible_scenarios[0]
        recommendation = f"⭐ **RECOMMENDED FEASIBLE STRATEGY:** Execute your journey using **{best['Mode Setting']}** mode under **{best['Wind Profile']}** dynamic specs. This minimizes total carbon output and battery heat degradation to only **{best['Trip Energy (kWh)']} kWh**, ensuring arrival with a secure safety margin (**{best['Final SOC']}**)."
    else:
        recommendation = "🚨 **ENGINEERING WARNING:** None of the tested operating modes fulfill both your arrival safety SOC limit and arrival time constraint. Recommend increasing your initial SOC, planning a charging stop, or lowering your target cruise speed manually."

    # Plotly generation
    fig = build_plotly_visualizations(res_sel, res_comp, inputs)

    return v_readout, badge_html, metrics_df, scenarios_df, recommendation, fig

# ------------------------------------------------------------------------------
# 5. PRESETS CONTROLLER
# ------------------------------------------------------------------------------
def apply_preset(preset_name):
    if preset_name == "Calm Motorway":
        return "Tesla Model 3 RWD", "BYD Atto 3 (60 kWh)", "Normal", 200, 150, 0.0, False, 100, 10, 4
    elif preset_name == "Strong Headwind":
        return "MG4 EV Standard", "Baseline Dummy EV", "Eco", 150, 150, -10.0, False, 90, 10, 3
    elif preset_name == "Full Cabin + Heating":
        return "Hyundai Ioniq 5 LR", "Tesla Model 3 RWD", "Normal", 250, 350, -3.0, True, 100, 15, 4
    elif preset_name == "Low SOC Stress Test":
        return "Baseline Dummy EV", "MG4 EV Standard", "Eco", 120, 75, 5.0, False, 45, 10, 2
    else: # Reset Defaults
        return "Tesla Model 3 RWD", "Baseline Dummy EV", "Normal", 200, 150, 0.0, False, 80, 10, 4

# ------------------------------------------------------------------------------
# 6. GRADIO INTERFACE LAYOUT (STRICT HIGH-CONTRAST LIGHT MODE STYLE)
# ------------------------------------------------------------------------------
custom_layout_css = """
/* Force high-contrast legible light-theme backgrounds and pure black text colors globally */
body, html, .gradio-container {
    background-color: #ffffff !important;
    color: #000000 !important;
}

/* Ensure all headings, Markdown blocks, and text paragraphs are solid dark charcoal for readability */
.gradio-container p, 
.gradio-container span, 
.gradio-container label, 
.gradio-container div, 
.gradio-container h1, 
.gradio-container h2, 
.gradio-container h3, 
.gradio-container h4, 
.gradio-container h5, 
.gradio-container h6,
.gradio-container .prose {
    color: #000000 !important;
}

/* Style Form input elements, textareas, and Dropdown selectors with white background and solid black text */
.gradio-container input, 
.gradio-container select, 
.gradio-container textarea, 
.gradio-container .dropdown, 
.gradio-container .dropdown-trigger, 
.gradio-container .dropdown-menu, 
.gradio-container .dropdown-item, 
.gradio-container .dropdown select option {
    color: #000000 !important;
    background-color: #f7f9fa !important;
    border: 1.5px solid #222222 !important;
}

/* Style Table/Dataframe cells for explicit visibility */
.gradio-container table, 
.gradio-container th, 
.gradio-container td {
    background-color: #ffffff !important;
    color: #000000 !important;
    border: 1px solid #777777 !important;
}

/* Style buttons clearly */
.gradio-container button {
    border: 1.5px solid #222222 !important;
}

.main-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background-color: #ffffff;
    border-bottom: 2px solid #222222;
    padding: 10px 20px;
    margin-bottom: 20px;
}

.main-footer {
    text-align: center;
    padding: 15px 10px;
    margin-top: 30px;
    border-top: 2px solid #222222;
    background-color: #f7f9fa;
    color: #000000 !important;
    font-size: 1.1em;
    font-weight: bold;
}
"""

with gr.Blocks(css=custom_layout_css, title="EV Motorway Energy & Range Simulator") as demo:

    # Header with Swapped Logos
    gr.HTML(f"""
    <div class="main-header">
        <img src="{logo_left_b64}" style="height: 70px; width: auto; max-width: 160px;" />
        <h1 style="margin: 0; font-size: 1.6em; text-align: center; color: #111111; font-weight: bold;">
            UET Lahore: EV Motorway Energy Consumption Analyzer
        </h1>
        <img src="{logo_right_b64}" style="height: 70px; width: auto; max-width: 160px;" />
    </div>
    """)

    # Quick Scenario Presets Row
    with gr.Row():
        preset_calm = gr.Button("🍃 Calm Motorway", variant="secondary")
        preset_headwind = gr.Button("💨 Strong Headwind (10 m/s)", variant="secondary")
        preset_load = gr.Button("🔥 Full Cabin + Heating", variant="secondary")
        preset_soc = gr.Button("🚨 Low SOC Stress Test", variant="secondary")
        preset_reset = gr.Button("🔄 Reset Defaults", variant="stop")

    # Core Controls Area
    with gr.Row():
        # Section A: Inputs
        with gr.Column(scale=1):
            gr.Markdown("### 🛠️ Section A - Simulation Parameters")

            v_sel = gr.Dropdown(choices=list(VEHICLES_DB.keys()), value="Tesla Model 3 RWD", label="Primary EV Selection")
            comp_sel = gr.Dropdown(choices=list(VEHICLES_DB.keys()), value="Baseline Dummy EV", label="Comparison EV Selection")

            specs_readout = gr.Markdown("Specs loading...")

            mode_sel = gr.Radio(choices=list(MODE_SPEEDS.keys()), value="Normal", label="Active Speed / Driving Mode")

            with gr.Row():
                dist_inp = gr.Number(value=200.0, label="Journey Distance (km)", precision=1)
                payload_inp = gr.Number(value=150.0, label="Payload Mass (kg)", precision=1)

            with gr.Row():
                wind_inp = gr.Slider(minimum=-15.0, maximum=15.0, value=0.0, step=0.5, label="Wind Speed (m/s; Tailwind > 0)")
                heating_inp = gr.Checkbox(value=False, label="Cabin Heating System (1kW HVAC)")

            with gr.Row():
                init_soc_inp = gr.Slider(minimum=10, maximum=100, value=80, label="Initial Pack SOC (%)")
                min_soc_inp = gr.Slider(minimum=5, maximum=30, value=10, label="Safety Margin (Min SOC %)")

            max_time_inp = gr.Number(value=4.0, label="Max Journey Time Constraint (hours)")

            calc_btn = gr.Button("🚀 Compute Analytics", variant="primary")

        # Section B: Results Cards & Outputs
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Section B - Calculated Engineering Results")
            badge_panel = gr.HTML()
            results_df_table = gr.Dataframe(interactive=False)

    # Section C: Plotly Visualization Area
    gr.Markdown("### 📈 Section C - Interactive Analytics & Telemetry Visualization")
    visualizations_plot = gr.Plot()

    # Section D: Scenario Matrix & Strategies
    gr.Markdown("### 🧬 Section D - Automated Scenario Comparison & Optimization Matrix")
    recommendation_panel = gr.Markdown()
    scenarios_df_table = gr.Dataframe(interactive=False)

    # Custom Footer with academic meta credentials
    gr.HTML(f"""
    <div class="main-footer">
        🚗 Automotive Engineering Centre, UET Lahore &nbsp;|&nbsp; 🧑‍🎓 Name: {STUDENT_NAME} &nbsp;|&nbsp; 📝 Roll Numbers: {ROLL_NUMBER_1} & {ROLL_NUMBER_2}
    </div>
    """)

    # Set Event Handlers & Bindings
    calc_btn.click(
        fn=handle_engine,
        inputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp],
        outputs=[specs_readout, badge_panel, results_df_table, scenarios_df_table, recommendation_panel, visualizations_plot]
    )

    # Bind preset triggers
    preset_calm.click(fn=lambda: apply_preset("Calm Motorway"), inputs=[], outputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp]).then(fn=handle_engine, inputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp], outputs=[specs_readout, badge_panel, results_df_table, scenarios_df_table, recommendation_panel, visualizations_plot])
    preset_headwind.click(fn=lambda: apply_preset("Strong Headwind"), inputs=[], outputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp]).then(fn=handle_engine, inputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp], outputs=[specs_readout, badge_panel, results_df_table, scenarios_df_table, recommendation_panel, visualizations_plot])
    preset_load.click(fn=lambda: apply_preset("Full Cabin + Heating"), inputs=[], outputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp]).then(fn=handle_engine, inputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp], outputs=[specs_readout, badge_panel, results_df_table, scenarios_df_table, recommendation_panel, visualizations_plot])
    preset_soc.click(fn=lambda: apply_preset("Low SOC Stress Test"), inputs=[], outputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp]).then(fn=handle_engine, inputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp], outputs=[specs_readout, badge_panel, results_df_table, scenarios_df_table, recommendation_panel, visualizations_plot])
    preset_reset.click(fn=lambda: apply_preset("Reset"), inputs=[], outputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp]).then(fn=handle_engine, inputs=[v_sel, comp_sel, mode_sel, dist_inp, payload_inp, wind_inp, heating_inp, init_soc_inp, min_soc_inp, max_time_inp], outputs=[specs_readout, badge_panel, results_df_table, scenarios_df_table, recommendation_panel, visualizations_plot])

# Launch Interface with Share capability
demo.launch(share=True, inline=True)