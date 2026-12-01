"""Teledyne FLIR Boson+ 640 sensor-camera profile for `world.sensor_camera(**BOSON_640P)`."""

BOSON_640P = {
    "width": 640,
    "height": 512,
    "fps": 60.0,
    "lens_hfov": 18.0,
    "effect": "lwir",
    "ev100": 11.6,
    "effect_params": {
        "palette": "white_hot",
        # scene
        "t_air_c": 30.0,
        "t_sky_zenith_c": -50.0,
        "t_base_c": 45.0,
        "sun_gain": 20.4,
        "transmission_km": 8.0,
        # ground detail finer than the terrain texture
        "clutter_sigma_c": 1.5,
        "clutter_scale_m": 8.0,
        "clutter_gain": 0.72,
        "clutter_octaves": 7,
        # detector
        "dde": 1.6,
        "mtf_blur_px": 0.166,
        "vignette": 0.1,
        "sky_offset_dn": 2.0,
        "temporal_noise_sigma_dn": 2.526,
        "column_fpn_sigma_dn": 0.25,
        "dead_pixel_ppm": 0.0,
        "agc": {
            "mode": "auto",
            "min_c": 20.0,
            "max_c": 60.0,
            "gamma": 1.0,
            "low": 0.0119,
            "high": 0.99,
            "target_median": 0.40,
            "hot_tail_median": 0.5,
            "smoothing": 0.9,
            "min_span_c": 2.0,
            "max_span_c": 120.0,
            "gamma_range": [0.25, 4.0],
            "min_ground_fraction": 0.02,
            "stats_range_c": [0.0, 100.0],
            "update_hz": 10.0,
        },
    },
}
