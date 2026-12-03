# C9 model and output conventions

- **Fit:** Each basal body contributes equally. Tracks are aligned at the midpoint of their observed axial range without stretching. The model fits changes in radius, azimuth and roll along the axis.
- **Units and poses:** Set `--pixel-size` in Å/pixel. Fitting uses nm; the output STAR stores coordinates in pixels and RELION Euler angles in degrees. The reference axis is +Z, with zero origin shifts.
- **Reference span:** By default, the display length is based on the 60th percentile of observed axial spans (maximum minus minimum along each basal body's axis, including gaps). Points are spaced uniformly along Z. This is not a measurement of full anatomical length.
- **Extrapolation:** `reference_particle_contract.csv` flags generated points outside the common fitted range as `outside_joint_common_core`.
