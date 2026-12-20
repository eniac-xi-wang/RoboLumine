window.EXPERIMENT = {
  "stats": {
    "native": [
      [
        1098,
        1500
      ],
      [
        1127,
        1500
      ]
    ],
    "native_spatial": [
      [
        331,
        500
      ],
      [
        423,
        500
      ]
    ],
    "native_object": [
      [
        414,
        500
      ],
      [
        329,
        500
      ]
    ],
    "native_goal": [
      [
        353,
        500
      ],
      [
        375,
        500
      ]
    ],
    "yaw_m30": [
      [
        1056,
        1500
      ],
      [
        45,
        1500
      ]
    ],
    "yaw_m30_spatial": [
      [
        318,
        500
      ],
      [
        35,
        500
      ]
    ],
    "yaw_m30_object": [
      [
        395,
        500
      ],
      [
        0,
        500
      ]
    ],
    "yaw_m30_goal": [
      [
        343,
        500
      ],
      [
        10,
        500
      ]
    ],
    "yaw_p30": [
      [
        1069,
        1500
      ],
      [
        77,
        1500
      ]
    ],
    "yaw_p30_spatial": [
      [
        340,
        500
      ],
      [
        16,
        500
      ]
    ],
    "yaw_p30_object": [
      [
        402,
        500
      ],
      [
        0,
        500
      ]
    ],
    "yaw_p30_goal": [
      [
        327,
        500
      ],
      [
        61,
        500
      ]
    ],
    "recovery": [
      [
        72,
        100
      ],
      [
        41,
        100
      ]
    ],
    "recovery_object": [
      [
        72,
        100
      ],
      [
        41,
        100
      ]
    ],
    "gain": [
      [
        176,
        300
      ],
      [
        217,
        300
      ]
    ],
    "gain_spatial": [
      [
        51,
        100
      ],
      [
        78,
        100
      ]
    ],
    "gain_object": [
      [
        65,
        100
      ],
      [
        59,
        100
      ]
    ],
    "gain_goal": [
      [
        60,
        100
      ],
      [
        80,
        100
      ]
    ],
    "combined": [
      [
        186,
        300
      ],
      [
        15,
        300
      ]
    ],
    "combined_spatial": [
      [
        54,
        100
      ],
      [
        2,
        100
      ]
    ],
    "combined_object": [
      [
        76,
        100
      ],
      [
        0,
        100
      ]
    ],
    "combined_goal": [
      [
        56,
        100
      ],
      [
        13,
        100
      ]
    ],
    "timed": [
      [
        139,
        300
      ],
      [
        8,
        300
      ]
    ],
    "timed_spatial": [
      [
        43,
        100
      ],
      [
        1,
        100
      ]
    ],
    "timed_object": [
      [
        42,
        100
      ],
      [
        0,
        100
      ]
    ],
    "timed_goal": [
      [
        54,
        100
      ],
      [
        7,
        100
      ]
    ],
    "yaw": [
      [
        2125,
        3000
      ],
      [
        122,
        3000
      ]
    ],
    "drop": [
      [
        70,
        83
      ],
      [
        41,
        75
      ]
    ],
    "unseen": [
      [
        962,
        1358
      ],
      [
        1019,
        1358
      ]
    ]
  },
  "clips": [
    {
      "id": "milk",
      "steps": 219,
      "task": "libero_object_t7",
      "language": "pick up the milk and place it in the basket",
      "initial": 41,
      "trigger": 68,
      "group": "recovery",
      "fps": 20,
      "yaw": 0,
      "drop_cm": 6.096291843868279,
      "plans": [
        0,
        28,
        112,
        148,
        204
      ]
    },
    {
      "id": "bowl",
      "steps": 134,
      "task": "libero_spatial_t2",
      "language": "pick up the black bowl from table center and place it on the plate",
      "initial": 10,
      "trigger": null,
      "group": "yaw_p30",
      "fps": 20,
      "yaw": 30,
      "drop_cm": null,
      "plans": [
        0,
        28,
        76,
        108
      ]
    },
    {
      "id": "drawer",
      "steps": 133,
      "task": "libero_goal_t0",
      "language": "open the middle drawer of the cabinet",
      "initial": 19,
      "trigger": null,
      "group": "native",
      "fps": 20,
      "yaw": 0,
      "drop_cm": null,
      "plans": [
        0,
        52,
        104,
        116,
        132
      ]
    },
    {
      "id": "bottle",
      "steps": 145,
      "task": "libero_goal_t2",
      "language": "put the wine bottle on top of the cabinet",
      "initial": 38,
      "trigger": null,
      "group": "native",
      "fps": 20,
      "yaw": 0,
      "drop_cm": null,
      "plans": [
        0,
        12,
        72,
        128
      ]
    },
    {
      "id": "stove",
      "steps": 94,
      "task": "libero_goal_t7",
      "language": "turn on the stove",
      "initial": 29,
      "trigger": null,
      "group": "native",
      "fps": 20,
      "yaw": 0,
      "drop_cm": null,
      "plans": [
        0,
        36,
        60,
        72
      ]
    },
    {
      "id": "basket",
      "steps": 155,
      "task": "libero_object_t0",
      "language": "pick up the alphabet soup and place it in the basket",
      "initial": 21,
      "trigger": null,
      "group": "native",
      "fps": 20,
      "yaw": 0,
      "drop_cm": null,
      "plans": [
        0,
        28,
        84,
        140
      ]
    }
  ]
};
