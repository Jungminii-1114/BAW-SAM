"""
This is the budget controller.

The budget controller divides a fixed total query budget B between uniform and wavelet-guided singleton querires.

B_u = \lambda B, B_w = B - B_u

where lambda controls the uniform-query fraction. WGSM receives B_w as an external target and never adds querires beyond 
the total budget. If it cannot produce B_w unique wavelet-guided queries, the dificit is transferrerd to the uniform branch.

Thus, the final query pool satisfies |Q| = B whenever enough unique valid coordinates are available. 
The controller manages only budget allocation and deficit transfer; It doesn't generate or score query points.
"""