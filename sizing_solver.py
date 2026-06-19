import numpy as np
import matplotlib.pyplot as plt

class Atmosphere:
   
    @staticmethod
    def get_properties(h_m):
        """
        Returns:
            temp_K: Temperature in Kelvin
            density_ratio_sigma: Density ratio (rho / rho_sl)
            density_kg_m3: Density in kg/m3
            sound_speed_m_s: Speed of sound in m/s
        """
        rho_sl = 1.225
        t_sl = 288.16
        
        # Temperature is the same in both (linear lapse rate of -6.5 K / 1000m in troposphere)
        temp_K = t_sl - 6.5 * (h_m / 1000.0)
        sound_speed_m_s = 20.0 * np.sqrt(temp_K)  # spreadsheet uses a = 20 * sqrt(T)
         
            # U.S. Standard Atmosphere 1976 troposphere model
            # T = T_sl - L * h, where L = 0.0065 K/m
            # P = P_sl * (T / T_sl) ^ (g / (L * R))
            # rho = rho_sl * (T / T_sl) ^ (g / (L * R) - 1)
            # g / (L * R) - 1 = 9.81 / (0.0065 * 287.05) - 1 = 5.25588 - 1 = 4.25588
        density_ratio_sigma = (temp_K / t_sl) ** 4.25588
            
        density_kg_m3 = density_ratio_sigma * rho_sl
        return temp_K, density_ratio_sigma, density_kg_m3, sound_speed_m_s


class AircraftParameters:
    """
    Holds the aircraft design constants and coefficients.
    """
    def __init__(self, mass_kg=10000.0, aspect_ratio=2.0, efficiency=0.8,
                 cd0_sub=0.016, cd0_sup=0.035, k_sup=0.4, k_sub=0.16,
                 cl_max_to=2.2, s_g_m=900.0, maximum_thrust_N=150000.0,
                 g=9.81, rho_sl=1.225, beta_acc=0.8):
        self.mass = mass_kg
        self.AR = aspect_ratio
        self.e = efficiency
        self.cd0_sub = cd0_sub
        self.cd0_sup = cd0_sup
        self.k_sup = k_sup
        self.k_sub = k_sub
        self.cl_max_to = cl_max_to
        self.s_g = s_g_m
        self.g = g
        self.rho_sl = rho_sl
        self.beta_acc = beta_acc
        self.maximum_thrust_N = maximum_thrust_N
        
        # Subsonic K calculation
        self.k_sub = 1.0 / (np.pi * self.AR * self.e)

    @classmethod
    def from_json(cls, filepath):
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(**data)


class SizingCase:
    """
    Base class representing a constraint case.
    """
    def __init__(self, name, altitude_m, mach=None, load_factor=1.0, beta=0.78):
        self.name = name
        self.altitude = altitude_m
        self.mach = mach
        self.n = load_factor
        self.beta = beta

    def calculate_tw(self, ws_range, params):
        """
        Calculate required T/W at sea level for a range of wing loadings.
        """
        raise NotImplementedError


class LevelFlightCase(SizingCase):
    """
    Case 1 & 2: Constant altitude, constant speed level flight (or dash).
    """
    def calculate_tw(self, ws_range, params):
        temp, sigma, rho, a = Atmosphere.get_properties(self.altitude)
        V = self.mach * a
        q = 0.5 * rho * V ** 2
        alpha = sigma ** 0.7
        
        # Determine aerodynamic coefficients
        is_supersonic = self.mach >= 1.0
        
       
        cd0 = params.cd0_sup if is_supersonic else params.cd0_sub
        K = params.k_sup if is_supersonic else params.k_sub
            
        const1 = q * cd0 / self.beta
        const2 = K * self.beta * (self.n ** 2) / q
        
        # T/W calculation
        term1 = const1 / ws_range
        term2 = const2 * ws_range
        
        tw_sl = (term1 + term2) * self.beta / alpha
        return tw_sl


class SustainedTurnCase(SizingCase):
    """
    Case 3: Sustained g-turn at constant altitude and speed.
    """
    def calculate_tw(self, ws_range, params):
        temp, sigma, rho, a = Atmosphere.get_properties(self.altitude)
        V = self.mach * a
        q = 0.5 * rho * V ** 2
        alpha = sigma ** 0.7
        
        is_supersonic = self.mach >= 1.0
        cd0 = params.cd0_sup if is_supersonic else params.cd0_sub
        K = params.k_sup if is_supersonic else params.k_sub
        
        const1 = q * cd0 / self.beta
        const2 = K * self.beta * (self.n ** 2) / q
        
        term1 = const1 / ws_range
        term2 = const2 * ws_range
        
        tw_sl = (term1 + term2) * self.beta / alpha
        return tw_sl


class AccelerationCase(SizingCase):
    """
    Case 4: Horizontal acceleration from Mach M1 to M2 in time dt.
    """
    def __init__(self, name, altitude_m, m1=0.8, m2=1.2, dt_s=40.0, load_factor=1.0, beta=0.78):
        # Average Mach is evaluated
        m_avg = 0.5 * (m1 + m2)
        super().__init__(name, altitude_m, mach=m_avg, load_factor=load_factor, beta=beta)
        self.m1 = m1
        self.m2 = m2
        self.dt = dt_s

    def calculate_tw(self, ws_range, params):
        temp, sigma, rho, a = Atmosphere.get_properties(self.altitude)
        V_avg = self.mach * a
        q = 0.5 * rho * V_avg ** 2
        alpha = sigma ** 0.7
        
        # SPREADSHEET BUG: Case 4 (Mach average 1.0) uses subsonic coefficients
       
        is_supersonic = self.mach >= 1.0
        cd0 = params.cd0_sup if is_supersonic else params.cd0_sub
        K = params.k_sup if is_supersonic else params.k_sub
            # Correct acceleration term (no division by alpha or multiplication by beta_acc inside const3)
        const3 = (a / params.g) * (self.m2 - self.m1) / self.dt
            
        const1 = q * cd0 / self.beta
        const2 = K * self.beta * (self.n ** 2) / q
        
        term1 = const1 / ws_range
        term2 = const2 * ws_range
        
        
            # Correct scaling: only scale the total required local T/W by beta / alpha
            # local T/W = drag/weight + acc/g = (term1*beta + term2*beta + const3)
            # wait, local drag/weight = q*Cd0/(W_local/S) + K*(W_local/S)*n^2/q
            # Since W_local = beta * W_TO:
            # local drag/weight = q*Cd0/(beta * W/S) + K*beta*(W/S)*n^2/q
            # required local T/W = q*Cd0/(beta * W/S) + K*beta*(W/S)*n^2/q + (1/g)*dV/dt
            # required SL T/W = local T/W * beta / alpha
        tw_sl = (term1 + term2 + const3) * self.beta / alpha
            
        return tw_sl


class TakeoffCase(SizingCase):
    """
    Takeoff ground run S_G.
    Allows specifying custom takeoff roll distance (s_g_m) and max lift coefficient (cl_max_to).
    If omitted, falls back to global aircraft parameters.
    """
    def __init__(self, name, altitude_m=0.0, s_g_m=None, cl_max_to=None, load_factor=1.0, beta=0.78):
        super().__init__(name, altitude_m, mach=None, load_factor=load_factor, beta=beta)
        self.s_g = s_g_m
        self.cl_max_to = cl_max_to

    def calculate_tw(self, ws_range, params):
        s_g = self.s_g if self.s_g is not None else params.s_g
        cl_max_to = self.cl_max_to if self.cl_max_to is not None else params.cl_max_to
        
        tw_sl = 1.4 * ws_range / (params.g * cl_max_to * s_g)
        return tw_sl


class LandingCase(SizingCase):
    """
    Landing and approach case.
    Uses approach speed and lift limit to estimate low-speed thrust requirement.
    """
    def __init__(self, name, altitude_m=0.0, mach=None, cl_max_landing=2.8,
                 approach_factor=1.3, climb_grad=0.03, load_factor=1.0, beta=0.78):
        super().__init__(name, altitude_m, mach=mach, load_factor=load_factor, beta=beta)
        self.cl_max_landing = cl_max_landing
        self.approach_factor = approach_factor
        self.climb_grad = climb_grad

    def calculate_tw(self, ws_range, params):
        temp, sigma, rho, a = Atmosphere.get_properties(self.altitude)
        alpha = sigma ** 0.7

        if self.mach is None:
            # Use landing approach speed based on stall speed
            v_stall = np.sqrt(2.0 * ws_range / (rho * self.cl_max_landing))
            V = self.approach_factor * v_stall
        else:
            V = self.mach * a

        q = 0.5 * rho * V ** 2
        cd0 = params.cd0_sub
        K = params.k_sub

        Cl = ws_range / q
        if self.mach is not None:
            Cl = np.where(Cl <= self.cl_max_landing, Cl, np.nan)

        cd = cd0 + K * Cl ** 2
        tw_sl = (q * cd / ws_range + self.climb_grad) * self.beta / alpha
        return tw_sl


class ClimbCase(SizingCase):
    """
    Rate of Climb (ROC) constraint.
    Supports climb at maximum L/D speed (when mach=None) or at a specified Mach number.
    """
    def __init__(self, name, altitude_m, roc_m_s=200.0, mach=None, load_factor=1.0, beta=1.0):
        super().__init__(name, altitude_m, mach=mach, load_factor=load_factor, beta=beta)
        self.roc = roc_m_s

    def calculate_tw(self, ws_range, params):
        temp, sigma, rho, a = Atmosphere.get_properties(self.altitude)
        alpha = sigma ** 0.7
        
        is_supersonic = (self.mach >= 1.0) if (self.mach is not None) else False
        cd0 = params.cd0_sup if is_supersonic else params.cd0_sub
        K = params.k_sup if is_supersonic else params.k_sub
        
        if self.mach is None:
            # Climb at max L/D speed
            # V = sqrt(W/S) * sqrt(2 / (rho * sqrt(Cd0 / K)))
            i189 = np.sqrt(2.0 / (rho * np.sqrt(cd0 / K)))
            V = np.sqrt(ws_range) * i189
            
            # Spreadsheet climb formula (missing zero-lift drag)
            k189 = K * self.beta * (self.n ** 2) / rho
            induced_drag_term = k189 * ws_range / (V ** 2)
            climb_rate_term = self.roc / V
            
            
                # Correct Climb: include both zero-lift drag and induced drag (Total = 2 * induced at max L/D)
            tw_sl = (2.0 * induced_drag_term + climb_rate_term) * self.beta / alpha
        else:
            # Climb at a constant specified Mach number
            V = self.mach * a
            q = 0.5 * rho * V ** 2
            
            term1 = q * cd0 / (self.beta * ws_range)
            term2 = K * self.beta * (self.n ** 2) * ws_range / q
            climb_rate_term = self.roc / V
            
            # Required thrust-to-weight ratio
            tw_sl = (term1 + term2 + climb_rate_term) * self.beta / alpha
            
        return tw_sl


class ServiceCeilingCase(ClimbCase):
    """
    Service ceiling sizing case.
    Uses a small required rate of climb at high altitude to build a ceiling constraint.
    """
    def __init__(self, name, altitude_m, roc_m_s=0.5, mach=None, load_factor=1.0, beta=0.78):
        super().__init__(name, altitude_m, roc_m_s=roc_m_s, mach=mach, load_factor=load_factor, beta=beta)


class TurnRateCase(SizingCase):
    """
    Sizing constraint for a specified Turn Rate (deg/s).
    Supports Sustained Turn Rate (STR, when ps_m_s = 0) and
    Attained Turn Rate (ATR, trading energy for turn rate when ps_m_s < 0).
    """
    def __init__(self, name, altitude_m, mach, turn_rate_deg_s, ps_m_s=0.0, cl_max=None, beta=0.78):
        super().__init__(name, altitude_m, mach=mach, load_factor=1.0, beta=beta)
        self.turn_rate = turn_rate_deg_s
        self.ps = ps_m_s
        self.cl_max = cl_max

    def calculate_tw(self, ws_range, params):
        temp, sigma, rho, a = Atmosphere.get_properties(self.altitude)
        V = self.mach * a
        q = 0.5 * rho * V ** 2
        alpha = sigma ** 0.7
        
        # Convert turn rate to rad/s
        omega_rad = np.radians(self.turn_rate)
        
        # Calculate required load factor n
        n = np.sqrt(1.0 + (omega_rad * V / params.g)**2)
        self.n = n # Save calculated load factor for reference
        
        is_supersonic = self.mach >= 1.0
        cd0 = params.cd0_sup if is_supersonic else params.cd0_sub
        K = params.k_sup if is_supersonic else params.k_sub
        
        const1 = q * cd0 / self.beta
        const2 = K * self.beta * (n ** 2) / q
        
        term1 = const1 / ws_range
        term2 = const2 * ws_range
        ps_term = self.ps / V
        
        tw_sl = (term1 + term2 + ps_term) * self.beta / alpha
        
        # Aerodynamic lift limit check
        cl = n * self.beta * ws_range / q
        if self.cl_max is not None:
            # Mask out values exceeding CL_max by setting them to NaN
            tw_sl = np.where(cl <= self.cl_max, tw_sl, np.nan)
            
        return tw_sl


class SizingSolver:
    """
    Main solver class that aggregates the design parameters, runs the case constraints,
    solves for the design point, and generates plots.
    """
    def __init__(self, params, cases=None):
        self.params = params
        self.cases = cases or []

    def solve(self, ws_range):
        """
        Solves all constraint cases for the given range of wing loadings.
        Returns:
            dict of {case_name: tw_array}
        """
        results = {}
        for case in self.cases:
            tw_array = case.calculate_tw(ws_range, self.params)
            results[case.name] = tw_array
        return results

    def get_design_point(self, ws_range, tw_results):
        """
        Finds the critical (maximum required T/W) curve at each W/S.
        Then, identifies the design point (minimum T/W that satisfies all constraints).
        Since higher wing loading is generally preferred for smaller wing area (lower weight/drag),
        the design point is usually determined by the intersection of the critical constraint curve
        with the wing loading limit.
        If we select a target W/S (e.g. 3250 Pa as in the spreadsheet), we find the required T/W.
        """
        # Build array of maximum required T/W across all cases at each W/S
        all_tw = np.array([tw_results[name] for name in tw_results])
        critical_tw = np.nanmax(all_tw, axis=0)
        return critical_tw

    def plot_diagram(self, ws_range, tw_results, critical_tw, design_ws=3250.0, design_tw=1.2, available_tw=None, save_path=None):
        """
        Generates a premium matplotlib chart with case identifiers and shaded design space.
        """
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        fig, ax = plt.subplots(figsize=(11, 7.5), dpi=150)
        
        # Define premium color palette
        colors = {
            "Case 1": "#1f77b4",          # Blue
            "Case 2": "#aec7e8",          # Light blue
            "Case 3": "#ff7f0e",          # Orange
            "Case 4": "#ffbb78",          # Light orange
            "Case 5": "#2ca02c",          # Green
            "Case 6": "#d62728",          # Red
            "Case 7": "#9467bd",          # Purple
            "Case 8": "#bcbd22",          # Olive-green
            "Case 9": "#17becf",          # Teal
            "Critical": "#222222"         # Dark Grey/Black for critical boundary
        }
        
        # Plot each case, mapping colors using substring matching to accommodate descriptive names
        for name, tw in tw_results.items():
            color = None
            for key, val in colors.items():
                if key.lower() in name.lower():
                    color = val
                    break
            ax.plot(ws_range, tw, label=name, linewidth=2, color=color)
            
        # Plot critical boundary
        ax.plot(ws_range, critical_tw, label="Critical Boundary (T/W Min)", color=colors["Critical"], linestyle="--", linewidth=2.5)
        
        # Set dynamic y-limit so high-thrust cases (like Turn in corrected mode) are fully visible
        max_crit = np.max(critical_tw)
        ylim_max = float(max(3.0, np.ceil(max_crit * 1.15)))
        
        if available_tw is not None:
            ylim_max = max(ylim_max, float(np.ceil(available_tw * 1.15)))
            
        ax.set_ylim(0.0, ylim_max)
        
        if available_tw is not None:
            # Plot upper bound and shade between critical and available T/W
            ax.axhline(y=available_tw, color='darkred', linestyle='-.', linewidth=2, label=f"Max Available T/W ({available_tw:.2f})")
            ax.fill_between(ws_range, critical_tw, available_tw, where=(critical_tw <= available_tw), color='#2ca02c', alpha=0.12, label='Feasible Design Space')
        else:
            # Shade the feasible design space (region above the critical constraint boundary)
            ax.fill_between(ws_range, critical_tw, ylim_max, color='#2ca02c', alpha=0.12, label='Feasible Design Space')
        
        # Plot design point
        ax.plot(design_ws, design_tw, marker='o', color='magenta', markersize=10, label=f"Design Point ({design_ws} Pa, {design_tw})")
        ax.annotate(f"Design Point\nW/S = {design_ws} Pa\nT/W = {design_tw}",
                    xy=(design_ws, design_tw), xytext=(design_ws - 600, design_tw + (ylim_max * 0.05)),
                    arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
                    fontsize=10, fontweight='bold', bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="magenta", lw=1.5))
        
        # Style chart
        ax.set_title("Aircraft Sizing Constraint Diagram (T/W vs W/S)", fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel("Wing Loading, W/S (N/m²)", fontsize=11, labelpad=8)
        ax.set_ylabel("Thrust-to-Weight Ratio, T/W", fontsize=11, labelpad=8)
        ax.set_xlim(np.min(ws_range), np.max(ws_range))
        
        # Add legend and grid
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", shadow=True)
        ax.grid(True, linestyle=":", alpha=0.6)
        
        # Add a water mark / design info
        ax.text(0.02, 0.05, "Conceptual Aircraft Sizing Tool\nMattingly Equations",
                transform=ax.transAxes, fontsize=9, alpha=0.4, verticalalignment='bottom')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            print(f"Plot saved successfully to: {save_path}")
        return fig
