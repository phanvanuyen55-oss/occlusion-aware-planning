"""Existing static-wall HOCBF algebra without importing a QP solver.

p1,p2 have units 1/s; speed L/s; clearance and buffer L. The returned RHS
has units L/s^2. A moving actor's Euclidean gap is not this static-wall model.
"""


def static_wall_constraint(speed,clearance,buffer,p1,p2):
    return 1.0,float(-(p1+p2)*speed+p1*p2*(clearance-buffer))
