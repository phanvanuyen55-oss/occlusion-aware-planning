"""
 (Single Source of Truth)
 (DDD) ?
"""

from dataclasses import dataclass, field, asdict
from typing import Tuple, List, Optional, Dict, Any


@dataclass
class GlobalVehicleState:
    """
    ?(Traffic Participant Entity)
    ?Single Source of Truth?
    """
    # --- 1. ?(Dynamic Kinematic States) ---
    x: float = 0.0  # /X (m)
    y: float = 0.0  # /Y (m)
    v: float = 0.0  #  (m/s)
    phi: float = 0.0  # ?(rad)
    a: float = 0.0  #  (m/s^2)
    omega: float = 0.0  #  (rad/s)
    p_e: float = 0.0  # ?D/Frenet S (m)

    # --- 2.  (Physical & Geometric Properties) ---
    # ?(CAR) ?
    length: float = 4.8  # ?(m)
    width: float = 1.8  # ?(m)

    # --- 3. ?(Risk Potential Field Parameters) ---
    k_type: float = 1.0  # 
    sigma_0: float = 3.0  # ?()
    sigma_y: float = 0.1  # ?()
    A_base: float = 10.0  # ?
    lam: float = 2.0  # ?(m)

    # ==========================================
    # ?(Domain Behaviors & Adapters)
    # ==========================================

    def get_longitudinal_state(self) -> Tuple[float, float]:
        """
         CBF ?

        Returns:
            Tuple[float, float]: ( p_e, ?v)
        """
        return self.p_e, self.v

    def to_dict(self) -> Dict[str, Any]:
        """
        [
        ?
        ?explicit_field.py?
        """
        return asdict(self)

    # ==========================================
    #  (Domain Factory Methods)
    # ?
    # ==========================================

    @classmethod
    def create_car(cls, x: float, y: float, v: float = 0.0, phi: float = 0.0,
                   a: float = 0.0, omega: float = 0.0, p_e: float = 0.0) -> 'GlobalVehicleState':
        """ (CAR) """
        return cls(
            x=x, y=y, v=v, phi=phi, a=a, omega=omega, p_e=p_e,
            length=4.8, width=1.8, k_type=1.0,
            sigma_0=3.0, sigma_y=1.5, A_base=10.0, lam=1.5
        )

    @classmethod
    def create_truck(cls, x: float, y: float, v: float = 0.0, phi: float = 0.0,
                     a: float = 0.0, omega: float = 0.0, p_e: float = 0.0) -> 'GlobalVehicleState':
        """??(TRUCK) """
        return cls(
            x=x, y=y, v=v, phi=phi, a=a, omega=omega, p_e=p_e,
            length=12.0, width=2.5, k_type=1.5,
            sigma_0=5.0, sigma_y=0.8, A_base=15.0, lam=4.0
        )

    @classmethod
    def create_pedestrian(cls, x: float, y: float, v: float = 0.0, phi: float = 0.0,
                          a: float = 0.0, omega: float = 0.0, p_e: float = 0.0) -> 'GlobalVehicleState':
        """?(PEDESTRIAN) """
        return cls(
            x=x, y=y, v=v, phi=phi, a=a, omega=omega, p_e=p_e,
            length=0.5, width=0.5, k_type=0.6,
            sigma_0=1.2, sigma_y=1.2, A_base=5.0, lam=0.0
        )

    @classmethod
    def create_e_bike(cls, x: float, y: float, v: float = 0.0, phi: float = 0.0,
                      a: float = 0.0, omega: float = 0.0, p_e: float = 0.0) -> 'GlobalVehicleState':
        """/?(E_BIKE) """
        return cls(
            x=x, y=y, v=v, phi=phi, a=a, omega=omega, p_e=p_e,
            length=1.8, width=0.8, k_type=0.8,
            sigma_0=2.0, sigma_y=1.0, A_base=8.0, lam=0.5
        )


@dataclass
class BlindZoneTopology:
    """
    ?(Value Object)
    ?
    """
    p_occ_worst: Tuple[float, float] = (0.0, 0.0)  #  (x, y)
    has_potential_conflict: bool = False  # ?
    d_los: float = 50.0  #  / Line of Sight (m)


@dataclass
class SimulationFrameData:
    """
     (Data Transfer Object)
    ?
    """
    ego_state: GlobalVehicleState  # ?
    target_vehicle_state: Optional[GlobalVehicleState] = None  # /?
    p_hidden: float = 0.0  #  P_k
    hidden_abnormal_evidence: float = 0.0
    explicit_obs: List[Tuple[float, float]] = field(default_factory=list)  #  ()
