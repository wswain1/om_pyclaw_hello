model PlenumPiston
  // Top-level FMU Interface Connectors (ICD)
  Modelica.Blocks.Interfaces.RealInput m_flow_in(unit="kg/s") "Mass flow entering plenum from shock pipe";
  Modelica.Blocks.Interfaces.RealInput H_flow_in(unit="W") "Total enthalpy flow entering plenum from shock pipe";
  
  Modelica.Blocks.Interfaces.RealOutput P_plenum(unit="Pa") "Instantaneous plenum pressure";
  Modelica.Blocks.Interfaces.RealOutput T_plenum(unit="K") "Instantaneous plenum temperature";
  Modelica.Blocks.Interfaces.RealOutput x_piston(unit="m") "Piston displacement";

  // Physical Parameters (Air ideal gas approximation for Hello World)
  parameter Real R = 287.05 "Specific gas constant [J/(kg.K)]";
  parameter Real cv = 718.0 "Specific heat at constant volume [J/(kg.K)]";
  parameter Real A_piston = 0.00456 "Piston area (~3 in dia) [m^2]";
  parameter Real V_dead = 0.0005 "Initial plenum dead volume [m^3]";
  parameter Real P_amb = 101325.0 "Ambient backpressure on spring side [Pa]";
  
  // Initial Conditions
  parameter Real P0 = 101325.0 "Initial plenum pressure [Pa]";
  parameter Real T0 = 300.0 "Initial plenum temperature [K]";

  // Lumped Control Volume States
  Real m(start = P0 * V_dead / (R * T0), fixed = true) "Gas mass in plenum [kg]";
  Real U(start = (P0 * V_dead / (R * T0)) * cv * T0, fixed = true) "Internal energy in plenum [J]";
  Real V "Instantaneous plenum volume [m^3]";

  // Mechanical Piston Components (Stiction + Spring + Damper + Hard Stops)
  Modelica.Mechanics.Translational.Components.MassWithStopAndFriction piston(
    m = 0.5,
    smax = 0.15,
    smin = 0.0,
    F_prop = 5.0,
    F_Coulomb = 289.0,  // ~65 lbf running friction
    F_Stribeck = 156.0, // Additional ~35 lbf breakaway -> ~100 lbf stiction
    fexp = 100.0,
    s(start = 0.0, fixed = true),
    v(start = 0.0, fixed = true)
  );
  Modelica.Mechanics.Translational.Components.SpringDamper springDamper(
    c = 15000.0,
    d = 50.0,
    s_rel0 = 0.02 // Preload compression
  );
  Modelica.Mechanics.Translational.Components.Fixed housing(s0 = 0.0);
  Modelica.Mechanics.Translational.Sources.Force gasForce;
  Modelica.Blocks.Sources.RealExpression forceExpr(y = (P_plenum - P_amb) * A_piston);

equation
  // Variable plenum volume
  V = V_dead + A_piston * piston.s;

  // Conservation of Mass & Energy in Plenum
  der(m) = m_flow_in;
  der(U) = H_flow_in - P_plenum * der(V);

  // Ideal Gas State Equations
  T_plenum = U / (m * cv);
  P_plenum = (m * R * T_plenum) / V;
  x_piston = piston.s;

  // Mechanical Connections
  connect(forceExpr.y, gasForce.f);
  connect(gasForce.flange, piston.flange_a);
  connect(piston.flange_b, springDamper.flange_a);
  connect(springDamper.flange_b, housing.flange);

  annotation(experiment(StopTime = 0.05, Tolerance = 1e-6));
end PlenumPiston;
