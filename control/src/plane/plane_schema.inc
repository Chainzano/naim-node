R"SCHEMA({
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "NAIM plane, desired state v2",
  "description": "Fields, limits and defaults. planes.validate also checks rules between fields.",
  "type": "object",
  "required": ["version", "plane_name", "runtime"],
  "properties": {
    "version": {"const": 2, "description": "Version of this format."},
    "plane_name": {
      "type": "string",
      "description": "Name of the plane.",
      "pattern": "^[a-z0-9][a-z0-9-]{0,62}$"
    },
    "plane_mode": {
      "type": "string",
      "description": "llm: a plane with a model. compute: a plane for GPU tasks.",
      "enum": ["llm", "compute"],
      "default": "llm"
    },
    "protected": {
      "type": "boolean",
      "description": "NAIM does not merge the knowledge of the plane into the common Knowledge Vault. Managed inference and managed operations need it. Always on with features.secured_connection.",
      "default": false
    },
    "district": {
      "type": "string",
      "description": "District on the campus. No space at the start or the end. At most 64 bytes.",
      "pattern": "^[^ \\x00-\\x1f\\x7f]([^\\x00-\\x1f\\x7f]*[^ \\x00-\\x1f\\x7f])?$",
      "maxLength": 64
    },
    "model": {"$ref": "#/definitions/model"},
    "models": {
      "type": "array",
      "description": "More models of the plane.",
      "items": {"$ref": "#/definitions/model_member"},
      "minItems": 1,
      "maxItems": 8
    },
    "parent_plane": {
      "type": "string",
      "description": "Set by NAIM for a model of another plane.",
      "minLength": 1
    },
    "runtime": {"$ref": "#/definitions/runtime"},
    "infer": {"$ref": "#/definitions/infer"},
    "worker": {"$ref": "#/definitions/worker"},
    "placement": {"$ref": "#/definitions/placement"},
    "network": {"$ref": "#/definitions/network"},
    "resources": {"$ref": "#/definitions/resources"},
    "app": {"$ref": "#/definitions/app"},
    "apps": {
      "type": "array",
      "description": "Applications of the plane. Not together with app.",
      "items": {"$ref": "#/definitions/named_app"},
      "minItems": 1
    },
    "features": {"$ref": "#/definitions/features"},
    "skills": {"$ref": "#/definitions/skills"},
    "webgateway": {"$ref": "#/definitions/webgateway"},
    "knowledge": {"$ref": "#/definitions/knowledge"},
    "interaction": {"$ref": "#/definitions/interaction"},
    "office": {"$ref": "#/definitions/office"},
    "browsing": {"$ref": "#/definitions/webgateway"},
    "hooks": {
      "type": "object",
      "description": "Scripts of the plane.",
      "properties": {
        "post_deploy_script": {
          "type": ["string", "null"],
          "description": "Relative script path in the plane bundle, optionally prefixed with bundle://.",
          "pattern": "^(?!/)(?!.*/$)(?!bundle://(?:/|$))(?!.*(?:^|/)\\.{1,2}(?:/|$))[^\\x00-\\x1f\\x7f]+$"
        }
      }
    },
    "topology": false
  },
  "allOf": [
    {
      "if": {
        "properties": {
          "features": {
            "properties": {
              "turboquant": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]}
            },
            "required": ["turboquant"]
          }
        },
        "required": ["features"]
      },
      "then": {
        "properties": {
          "runtime": {
            "properties": {
              "gpu_backend": {"enum": ["cpu", "cuda", "rocm"]},
              "gpu_backend_by_node": {"additionalProperties": {"enum": ["cpu", "cuda", "rocm"]}}
            }
          }
        }
      }
    },
    {
      "if": {
        "allOf": [
          {
            "properties": {
              "features": {
                "properties": {
                  "turboquant": {
                    "properties": {"enabled": {"const": true}},
                    "required": ["enabled"]
                  }
                },
                "required": ["turboquant"]
              }
            },
            "required": ["features"]
          },
          {
            "properties": {
              "runtime": {
                "allOf": [
                  {"properties": {"engine": {"const": "vllm"}}, "required": ["engine"]},
                  {"properties": {"kv_cache_dtype": {"const": "auto"}}}
                ]
              }
            }
          }
        ]
      },
      "then": {
        "properties": {
          "runtime": {"properties": {"attention_backend": {"not": {"const": "TRITON_ATTN"}}}}
        }
      }
    },
    {
      "if": {
        "properties": {
          "runtime": {
            "properties": {"vllm_fp8_scale_policy": {"const": "required"}},
            "required": ["vllm_fp8_scale_policy"]
          }
        }
      },
      "then": {
        "anyOf": [
          {
            "properties": {
              "runtime": {
                "properties": {"vllm_fp8_scale_artifact": {"minLength": 1}},
                "required": ["vllm_fp8_scale_artifact"]
              }
            }
          },
          {
            "properties": {
              "runtime": {
                "properties": {"kv_cache_dtype": {"pattern": "^turboquant_"}},
                "required": ["kv_cache_dtype"]
              }
            }
          },
          {
            "allOf": [
              {
                "properties": {
                  "features": {
                    "properties": {
                      "turboquant": {
                        "properties": {"enabled": {"const": true}},
                        "required": ["enabled"]
                      }
                    },
                    "required": ["turboquant"]
                  }
                },
                "required": ["features"]
              },
              {"properties": {"runtime": {"properties": {"kv_cache_dtype": {"const": "auto"}}}}}
            ]
          }
        ]
      }
    },
    {
      "if": {
        "properties": {
          "interaction": {
            "anyOf": [
              {
                "properties": {"response_protocol": {"const": "public-v1"}},
                "required": ["response_protocol"]
              },
              {
                "properties": {
                  "profiles": {
                    "not": {
                      "additionalProperties": {
                        "not": {
                          "properties": {"response_protocol": {"const": "public-v1"}},
                          "required": ["response_protocol"]
                        }
                      }
                    }
                  }
                },
                "required": ["profiles"]
              }
            ]
          }
        },
        "required": ["interaction"]
      },
      "then": {
        "properties": {
          "skills": {
            "allOf": [
              {"properties": {"enabled": {"const": true}}, "required": ["enabled"]},
              {
                "properties": {"factory_skill_ids": {"minItems": 1}},
                "required": ["factory_skill_ids"]
              }
            ]
          }
        },
        "required": ["skills"]
      }
    },
    {
      "if": {
        "properties": {
          "interaction": {
            "anyOf": [
              {
                "properties": {"response_protocol": {"const": "public-v1"}},
                "required": ["response_protocol"]
              },
              {
                "properties": {
                  "profiles": {
                    "not": {
                      "additionalProperties": {
                        "not": {
                          "properties": {"response_protocol": {"const": "public-v1"}},
                          "required": ["response_protocol"]
                        }
                      }
                    }
                  }
                },
                "required": ["profiles"]
              }
            ]
          }
        },
        "required": ["interaction"]
      },
      "then": {
        "description": "The other models have no Skills service.",
        "properties": {"models": false}
      }
    },
    {
      "if": {
        "properties": {
          "interaction": {
            "anyOf": [
              {
                "allOf": [
                  {
                    "properties": {"response_protocol": {"const": "public-v1"}},
                    "required": ["response_protocol"]
                  },
                  {
                    "properties": {"thinking_enabled": {"const": true}},
                    "required": ["thinking_enabled"]
                  }
                ]
              },
              {
                "properties": {
                  "profiles": {
                    "not": {
                      "additionalProperties": {
                        "not": {
                          "allOf": [
                            {
                              "properties": {"response_protocol": {"const": "public-v1"}},
                              "required": ["response_protocol"]
                            },
                            {
                              "properties": {"thinking_enabled": {"const": true}},
                              "required": ["thinking_enabled"]
                            }
                          ]
                        }
                      }
                    }
                  }
                },
                "required": ["profiles"]
              }
            ]
          }
        },
        "required": ["interaction"]
      },
      "then": {
        "properties": {
          "runtime": {
            "properties": {"reasoning_parser": {"minLength": 1}},
            "required": ["reasoning_parser"]
          }
        }
      }
    },
    {"not": {"required": ["app", "apps"]}},
    {"not": {"required": ["parent_plane", "models"]}},
    {
      "if": {"properties": {"plane_mode": {"const": "compute"}}, "required": ["plane_mode"]},
      "then": {
        "description": "Functions that need plane_mode llm.",
        "properties": {
          "models": false,
          "skills": false,
          "webgateway": false,
          "browsing": false,
          "office": {
            "not": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]}
          },
          "knowledge": {
            "not": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]}
          },
          "features": {
            "properties": {
              "maglev_service": {
                "not": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]}
              },
              "turboquant": {
                "not": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]}
              },
              "context_compression": {
                "not": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]}
              },
              "tool_disclosure": {
                "not": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]}
              },
              "voice_listener": {
                "not": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]}
              },
              "voice_maker": {
                "not": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]}
              }
            }
          }
        }
      },
      "else": {
        "required": ["model"],
        "properties": {
          "model": {
            "properties": {"served_model_name": {"minLength": 1}},
            "required": ["served_model_name"]
          },
          "runtime": {"properties": {"engine": {"enum": ["llama.cpp", "vllm"]}}}
        },
        "allOf": [
          {
            "if": {
              "properties": {
                "runtime": {
                  "properties": {"engine": {"const": "llama.cpp"}},
                  "required": ["engine"]
                }
              },
              "required": ["runtime"]
            },
            "then": {
              "allOf": [
                {"required": ["infer"], "properties": {"infer": {"required": ["replicas"]}}},
                {
                  "properties": {
                    "runtime": {
                      "properties": {"distributed_backend": {"enum": ["", "llama_rpc", "local"]}}
                    }
                  }
                }
              ]
            }
          },
          {
            "if": {
              "properties": {
                "runtime": {"properties": {"engine": {"const": "vllm"}}, "required": ["engine"]}
              },
              "required": ["runtime"]
            },
            "then": {
              "properties": {
                "runtime": {
                  "properties": {"distributed_backend": {"enum": ["mp", "ray", "local"]}}
                }
              }
            }
          }
        ]
      }
    },
    {
      "if": {
        "properties": {
          "runtime": {"properties": {"engine": {"const": "llama.cpp"}}, "required": ["engine"]}
        },
        "required": ["runtime"]
      },
      "then": {},
      "else": {"properties": {"infer": {"properties": {"replicas": false}}}}
    },
    {
      "if": {
        "properties": {
          "runtime": {
            "properties": {
              "engine": {
                "const": "llama.cpp"
              },
              "speculative_config": {
                "properties": {
                  "method": {
                    "const": "auto"
                  }
                },
                "required": [
                  "method"
                ]
              }
            },
            "required": [
              "engine",
              "speculative_config"
            ]
          }
        },
        "required": [
          "runtime"
        ]
      },
      "then": {
        "required": [
          "infer"
        ],
        "properties": {
          "infer": {
            "required": [
              "replicas"
            ],
            "properties": {
              "replicas": {
                "minimum": 2
              },
              "env": {
                "properties": {
                  "NAIM_REPLICA_UPSTREAMS": false
                }
              }
            }
          }
        }
      }
    }
  ],
  "definitions": {
    "environment": {
      "type": "object",
      "description": "Environment variables: names with text values.",
      "propertyNames": {"pattern": "^[A-Za-z_][A-Za-z0-9_]*$"},
      "additionalProperties": {"type": "string"}
    },
    "ports": {
      "type": "array",
      "description": "Ports that the node opens for the service.",
      "items": {
        "type": "object",
        "properties": {
          "host_ip": {
            "type": "string",
            "description": "IPv4 or IPv6 address on the node. The server checks the address.",
            "pattern": "^(([0-9]{1,3}\\.){3}[0-9]{1,3}|[0-9A-Fa-f.]*:[0-9A-Fa-f:.]*|)$",
            "default": "127.0.0.1"
          },
          "host_port": {"type": "integer", "description": "Port on the node."},
          "container_port": {"type": "integer", "description": "Port in the container."}
        }
      }
    },
    "storage": {
      "type": "object",
      "description": "Private disk of the service.",
      "properties": {
        "size_gb": {"type": "integer", "description": "Size in GB."},
        "mount_path": {
          "type": "string",
          "description": "Folder in the container.",
          "default": "/naim/private"
        }
      }
    },
    "start": {
      "type": "object",
      "description": "How the container starts.",
      "properties": {
        "type": {
          "type": "string",
          "description": "command or script.",
          "examples": ["command", "script"]
        },
        "command": {"type": "string", "description": "Command line for type command."},
        "script_ref": {
          "type": "string",
          "description": "Script of the bundle for type script, for example bundle://deploy/run.sh."
        }
      },
      "allOf": [
        {
          "if": {"properties": {"type": {"const": "script"}}, "required": ["type"]},
          "then": {"properties": {"script_ref": {"minLength": 1}}, "required": ["script_ref"]}
        },
        {
          "if": {"properties": {"type": {"const": "command"}}, "required": ["type"]},
          "then": {"properties": {"command": {"minLength": 1}}, "required": ["command"]}
        }
      ]
    },
    "backend_images": {
      "type": "object",
      "description": "Image for each GPU backend, for a plane with nodes of different backends.",
      "propertyNames": {"enum": ["cpu", "cuda", "rocm", "vulkan"]},
      "additionalProperties": {"type": "string", "minLength": 1}
    },
    "worker_resources": {
      "type": "object",
      "description": "GPU resources of the service.",
      "properties": {
        "placement_mode": {
          "type": "string",
          "description": "Who selects the GPU.",
          "enum": ["auto", "manual", "movable"],
          "default": "auto"
        },
        "share_mode": {
          "type": "string",
          "description": "Use of the GPU: alone or together with other services.",
          "enum": ["exclusive", "shared", "best-effort"],
          "default": "exclusive"
        },
        "gpu_fraction": {
          "type": "number",
          "description": "Part of the GPU, above 0 and up to 1. It is 1 with share_mode exclusive.",
          "exclusiveMinimum": 0,
          "maximum": 1,
          "default": 1.0
        },
        "memory_cap_mb": {
          "type": "integer",
          "description": "Limit of the GPU memory in MiB.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "priority": {
          "type": "integer",
          "description": "Not used for workers.",
          "minimum": 0,
          "maximum": 2147483647
        },
        "preemptible": {"type": "boolean", "description": "Not used for workers."}
      },
      "if": {"properties": {"share_mode": {"const": "exclusive"}}, "required": ["share_mode"]},
      "then": {"properties": {"gpu_fraction": {"const": 1}}}
    },
    "voice_listener_resources": {
      "type": "object",
      "description": "GPU resources of the service. A GPU needs worker.gpu_device or gpu_devices.",
      "properties": {
        "enabled": {"type": "boolean", "description": "The service uses these resources."},
        "gpu_enabled": {"type": "boolean", "description": "The service uses a GPU."},
        "share_mode": {
          "type": "string",
          "description": "Use of the GPU: alone or together with other services.",
          "enum": ["exclusive", "shared", "best-effort"],
          "default": "shared"
        },
        "gpu_fraction": {
          "type": "number",
          "description": "Part of the GPU, above 0 and up to 1. It is 1 with share_mode exclusive.",
          "exclusiveMinimum": 0,
          "maximum": 1,
          "default": 0.2
        },
        "memory_cap_mb": {
          "type": "integer",
          "description": "Limit of the GPU memory in MiB.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "priority": {
          "type": "integer",
          "description": "Priority on a shared GPU.",
          "default": 50,
          "minimum": 0,
          "maximum": 2147483647
        },
        "preemptible": {
          "type": "boolean",
          "description": "A service with a higher priority can stop this service."
        }
      },
      "if": {"properties": {"share_mode": {"const": "exclusive"}}, "required": ["share_mode"]},
      "then": {"properties": {"gpu_fraction": {"const": 1}}}
    },
    "voice_maker_resources": {
      "type": "object",
      "description": "GPU resources of the service. A GPU needs worker.gpu_device or gpu_devices.",
      "properties": {
        "enabled": {"type": "boolean", "description": "The service uses these resources."},
        "gpu_enabled": {"type": "boolean", "description": "The service uses a GPU."},
        "share_mode": {
          "type": "string",
          "description": "Use of the GPU: alone or together with other services.",
          "enum": ["exclusive", "shared", "best-effort"],
          "default": "shared"
        },
        "gpu_fraction": {
          "type": "number",
          "description": "Part of the GPU, above 0 and up to 1. It is 1 with share_mode exclusive.",
          "exclusiveMinimum": 0,
          "maximum": 1,
          "default": 0.25
        },
        "memory_cap_mb": {
          "type": "integer",
          "description": "Limit of the GPU memory in MiB.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "priority": {
          "type": "integer",
          "description": "Priority on a shared GPU.",
          "default": 45,
          "minimum": 0,
          "maximum": 2147483647
        },
        "preemptible": {
          "type": "boolean",
          "description": "A service with a higher priority can stop this service."
        }
      },
      "if": {"properties": {"share_mode": {"const": "exclusive"}}, "required": ["share_mode"]},
      "then": {"properties": {"gpu_fraction": {"const": 1}}}
    },
    "library_source": {
      "type": "object",
      "description": "Model in the library.",
      "properties": {
        "type": {"const": "library", "description": "Only library."},
        "path": {"type": "string", "description": "Absolute path of the model.", "pattern": "^/"},
        "paths": {
          "type": "array",
          "description": "Absolute paths of the model files.",
          "items": {"type": "string", "pattern": "^/"}
        },
        "node": {"type": "string", "description": "Node that stores the model."}
      },
      "required": ["type", "path"]
    },
    "app_model": {
      "type": "object",
      "description": "Model that the application gets as files.",
      "properties": {
        "name": {"type": "string", "description": "Name of the model.", "minLength": 1},
        "source": {"$ref": "#/definitions/library_source"},
        "mount_path": {
          "type": "string",
          "description": "Absolute path in the container.",
          "pattern": "^/[^\\x00-\\x1f\\x7f]*$"
        },
        "env": {
          "type": "string",
          "description": "Environment variable that gets the path.",
          "pattern": "^([A-Za-z_][A-Za-z0-9_]*)?$"
        },
        "required": {
          "type": "boolean",
          "description": "The service does not start without the model.",
          "default": true
        }
      },
      "required": ["name", "source", "mount_path"]
    },
    "app": {
      "type": "object",
      "description": "Application of the plane.",
      "properties": {
        "name": {"type": "string", "description": "Name of the application."},
        "primary": {
          "type": "boolean",
          "description": "The main application. Its instance has the name app-<plane>. Set it together with features.maglev_service."
        },
        "enabled": {"type": "boolean", "description": "The application runs.", "default": true},
        "image": {"type": "string", "description": "Container image."},
        "start": {"$ref": "#/definitions/start"},
        "env": {"$ref": "#/definitions/environment"},
        "publish": {"$ref": "#/definitions/ports"},
        "storage": {"$ref": "#/definitions/storage"},
        "memory_limit_mb": {
          "type": "integer",
          "description": "Limit of the RAM in MiB.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "memory_swap_limit_mb": {
          "type": "integer",
          "description": "Limit of RAM and swap in MiB. Needs memory_limit_mb and is not below it.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "models": {
          "type": "array",
          "description": "Models that the application gets as files. Each has its own name and mount_path.",
          "items": {"$ref": "#/definitions/app_model"}
        },
        "node": false,
        "volumes": false
      },
      "dependencies": {"memory_swap_limit_mb": ["memory_limit_mb"]},
      "if": {"properties": {"enabled": {"const": false}}, "required": ["enabled"]},
      "then": {},
      "else": {"properties": {"image": {"minLength": 1}}, "required": ["image"]}
    },
    "named_app": {
      "type": "object",
      "description": "Application of the plane.",
      "properties": {
        "name": {
          "type": "string",
          "description": "Name of the application, unique in the plane."
        },
        "primary": {
          "type": "boolean",
          "description": "The main application. At most one.",
          "default": false
        },
        "enabled": {"type": "boolean", "description": "The application runs.", "default": true},
        "image": {"type": "string", "description": "Container image."},
        "start": {"$ref": "#/definitions/start"},
        "env": {"$ref": "#/definitions/environment"},
        "publish": {"$ref": "#/definitions/ports"},
        "storage": {"$ref": "#/definitions/storage"},
        "memory_limit_mb": {
          "type": "integer",
          "description": "Limit of the RAM in MiB.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "memory_swap_limit_mb": {
          "type": "integer",
          "description": "Limit of RAM and swap in MiB. Needs memory_limit_mb and is not below it.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "models": {
          "type": "array",
          "description": "Models that the application gets as files. Each has its own name and mount_path.",
          "items": {"$ref": "#/definitions/app_model"}
        },
        "node": false,
        "volumes": false
      },
      "dependencies": {"memory_swap_limit_mb": ["memory_limit_mb"]},
      "if": {"properties": {"enabled": {"const": false}}, "required": ["enabled"]},
      "then": {},
      "else": {
        "allOf": [
          {"properties": {"name": {"minLength": 1}}, "required": ["name"]},
          {"properties": {"image": {"minLength": 1}}, "required": ["image"]}
        ]
      }
    },
    "completion_policy": {
      "type": "object",
      "description": "Limits of an answer.",
      "properties": {
        "response_mode": {
          "type": "string",
          "description": "Mode of the answer.",
          "examples": ["normal", "long", "very_long"]
        },
        "max_tokens": {"type": "integer", "description": "Tokens of one generation."},
        "target_completion_tokens": {
          "type": ["integer", "null"],
          "description": "Planned tokens of the full answer."
        },
        "max_continuations": {
          "type": "integer",
          "description": "How many times the answer can continue."
        },
        "max_total_completion_tokens": {
          "type": "integer",
          "description": "Tokens of the full answer."
        },
        "max_elapsed_time_ms": {
          "type": "integer",
          "description": "Time of the full answer in milliseconds."
        },
        "semantic_goal": {
          "type": ["string", "null"],
          "description": "What a complete answer is."
        }
      }
    },
    "profile_completion_policy": {
      "type": "object",
      "description": "Limits of an answer.",
      "properties": {
        "response_mode": {
          "type": "string",
          "description": "Mode of the answer.",
          "examples": ["normal", "long", "very_long"]
        },
        "max_tokens": {
          "type": "integer",
          "description": "Tokens of one generation.",
          "minimum": 1,
          "maximum": 1048576
        },
        "target_completion_tokens": {
          "type": ["integer", "null"],
          "description": "Planned tokens of the full answer."
        },
        "max_continuations": {
          "type": "integer",
          "description": "How many times the answer can continue.",
          "minimum": 0,
          "maximum": 32
        },
        "max_total_completion_tokens": {
          "type": "integer",
          "description": "Tokens of the full answer. Not below max_tokens.",
          "minimum": 1,
          "maximum": 1048576
        },
        "max_elapsed_time_ms": {
          "type": "integer",
          "description": "Time of the full answer in milliseconds.",
          "minimum": 1,
          "maximum": 3600000
        },
        "semantic_goal": {
          "type": ["string", "null"],
          "description": "What a complete answer is."
        }
      },
      "required": [
        "max_tokens", "max_continuations", "max_total_completion_tokens", "max_elapsed_time_ms"
      ]
    },
    "interaction_profile": {
      "type": "object",
      "description": "Other settings for a type of request.",
      "properties": {
        "image": {"type": ["string", "null"], "description": "Image of the interaction service."},
        "env": {"$ref": "#/definitions/environment"},
        "system_prompt": {
          "type": ["string", "null"],
          "description": "Instructions for each conversation."
        },
        "analysis_system_prompt": {
          "type": ["string", "null"],
          "description": "Instructions for the analysis step."
        },
        "response_streaming_enabled": {
          "type": "boolean",
          "description": "Send the answer in parts.",
          "default": true
        },
        "action_explanations_enabled": {
          "type": "boolean",
          "description": "Explain the actions to the user. Needs response_protocol public-v1.",
          "default": false
        },
        "thinking_enabled": {
          "type": "boolean",
          "description": "The model reasons before the answer. With public-v1 it needs runtime.reasoning_parser.",
          "default": false
        },
        "reasoning_summaries_enabled": {
          "type": "boolean",
          "description": "Show summaries of the reasoning. Needs public-v1 and thinking_enabled.",
          "default": false
        },
        "reasoning_trace": {
          "type": "boolean",
          "description": "A request with include_reasoning=true gets the reasoning in the answer. NAIM does not store it.",
          "default": false
        },
        "intermediate_output_enabled": {
          "type": "boolean",
          "description": "Show the output between steps.",
          "default": false
        },
        "response_protocol": {
          "type": "string",
          "description": "Protocol of the answers.",
          "enum": ["default", "public-v1"],
          "default": "default"
        },
        "response_skill_id": {
          "type": "string",
          "description": "Skill of skills.factory_skill_ids for the answers. Needed for public-v1, with skills.enabled."
        },
        "default_response_language": {
          "type": "string",
          "description": "Language of the answers.",
          "default": "en"
        },
        "supported_response_languages": {
          "type": "array",
          "description": "Languages of the answers.",
          "items": {"type": "string"}
        },
        "follow_user_language": {
          "type": "boolean",
          "description": "Answer in the language of the user.",
          "default": true
        },
        "default_temperature": {
          "type": ["number", "null"],
          "description": "Temperature of the sampling."
        },
        "default_top_p": {"type": ["number", "null"], "description": "Top-p of the sampling."},
        "knowledge_context_token_budget": {
          "type": "integer",
          "description": "Tokens of the knowledge in a request.",
          "minimum": 256,
          "maximum": 1048576
        },
        "reasoning": {
          "type": "object",
          "description": "Token limits. instant_budget is not above standard_budget.",
          "properties": {
            "instant_budget": {
              "type": "integer",
              "description": "Limit for a fast answer.",
              "minimum": 64,
              "maximum": 65536
            },
            "standard_budget": {
              "type": "integer",
              "description": "Limit for a normal answer.",
              "minimum": 64,
              "maximum": 65536
            }
          },
          "required": ["instant_budget", "standard_budget"],
          "additionalProperties": false
        },
        "completion_policy": {"$ref": "#/definitions/profile_completion_policy"},
        "long_completion_policy": {"$ref": "#/definitions/completion_policy"},
        "analysis_completion_policy": {"$ref": "#/definitions/completion_policy"},
        "analysis_long_completion_policy": {"$ref": "#/definitions/completion_policy"},
        "max_prompt_tokens": {
          "type": "integer",
          "description": "Tokens of the request.",
          "minimum": 256,
          "maximum": 1048576
        },
        "model": {
          "type": "string",
          "description": "Model of the plane: primary or a name of models.",
          "pattern": "^[a-z0-9][a-z0-9-]{0,23}$"
        },
        "profiles": false,
        "dispatch": false
      },
      "required": ["completion_policy", "max_prompt_tokens"],
      "allOf": [
        {
          "if": {
            "properties": {"response_protocol": {"const": "public-v1"}},
            "required": ["response_protocol"]
          },
          "then": {
            "properties": {"response_skill_id": {"minLength": 1}},
            "required": ["response_skill_id"]
          }
        },
        {
          "if": {
            "properties": {"action_explanations_enabled": {"const": true}},
            "required": ["action_explanations_enabled"]
          },
          "then": {
            "properties": {"response_protocol": {"const": "public-v1"}},
            "required": ["response_protocol"]
          }
        },
        {
          "if": {
            "properties": {"reasoning_summaries_enabled": {"const": true}},
            "required": ["reasoning_summaries_enabled"]
          },
          "then": {
            "allOf": [
              {
                "properties": {"response_protocol": {"const": "public-v1"}},
                "required": ["response_protocol"]
              },
              {
                "properties": {"thinking_enabled": {"const": true}},
                "required": ["thinking_enabled"]
              }
            ]
          }
        }
      ]
    },
    "interaction": {
      "type": "object",
      "description": "Settings of the conversations.",
      "properties": {
        "image": {"type": ["string", "null"], "description": "Image of the interaction service."},
        "env": {"$ref": "#/definitions/environment"},
        "system_prompt": {
          "type": ["string", "null"],
          "description": "Instructions for each conversation."
        },
        "analysis_system_prompt": {
          "type": ["string", "null"],
          "description": "Instructions for the analysis step."
        },
        "response_streaming_enabled": {
          "type": "boolean",
          "description": "Send the answer in parts.",
          "default": true
        },
        "action_explanations_enabled": {
          "type": "boolean",
          "description": "Explain the actions to the user. Needs response_protocol public-v1.",
          "default": false
        },
        "thinking_enabled": {
          "type": "boolean",
          "description": "The model reasons before the answer. With public-v1 it needs runtime.reasoning_parser.",
          "default": false
        },
        "reasoning_summaries_enabled": {
          "type": "boolean",
          "description": "Show summaries of the reasoning. Needs public-v1 and thinking_enabled.",
          "default": false
        },
        "reasoning_trace": {
          "type": "boolean",
          "description": "A request with include_reasoning=true gets the reasoning in the answer. NAIM does not store it.",
          "default": false
        },
        "intermediate_output_enabled": {
          "type": "boolean",
          "description": "Show the output between steps.",
          "default": false
        },
        "response_protocol": {
          "type": "string",
          "description": "Protocol of the answers.",
          "enum": ["default", "public-v1"],
          "default": "default"
        },
        "response_skill_id": {
          "type": "string",
          "description": "Skill of skills.factory_skill_ids for the answers. Needed for public-v1, with skills.enabled."
        },
        "default_response_language": {
          "type": "string",
          "description": "Language of the answers.",
          "default": "en"
        },
        "supported_response_languages": {
          "type": "array",
          "description": "Languages of the answers.",
          "items": {"type": "string"}
        },
        "follow_user_language": {
          "type": "boolean",
          "description": "Answer in the language of the user.",
          "default": true
        },
        "default_temperature": {
          "type": ["number", "null"],
          "description": "Temperature of the sampling."
        },
        "default_top_p": {"type": ["number", "null"], "description": "Top-p of the sampling."},
        "knowledge_context_token_budget": {
          "type": "integer",
          "description": "Tokens of the knowledge in a request.",
          "minimum": 256,
          "maximum": 1048576
        },
        "reasoning": {
          "type": "object",
          "description": "Token limits. instant_budget is not above standard_budget.",
          "properties": {
            "instant_budget": {
              "type": "integer",
              "description": "Limit for a fast answer.",
              "minimum": 64,
              "maximum": 65536
            },
            "standard_budget": {
              "type": "integer",
              "description": "Limit for a normal answer.",
              "minimum": 64,
              "maximum": 65536
            }
          },
          "required": ["instant_budget", "standard_budget"],
          "additionalProperties": false
        },
        "completion_policy": {"$ref": "#/definitions/completion_policy"},
        "long_completion_policy": {"$ref": "#/definitions/completion_policy"},
        "analysis_completion_policy": {"$ref": "#/definitions/completion_policy"},
        "analysis_long_completion_policy": {"$ref": "#/definitions/completion_policy"},
        "max_prompt_tokens": {
          "type": "integer",
          "description": "Tokens of the request. 0: no limit.",
          "default": 0,
          "minimum": 0,
          "maximum": 1048576
        },
        "dispatch": {
          "type": "object",
          "description": "Order of the waiting requests.",
          "properties": {
            "mode": {
              "type": "string",
              "description": "off, or the rule of the queue.",
              "enum": ["off", "fifo", "interactive_priority"]
            },
            "active_generations": {
              "type": "integer",
              "description": "Generations at the same time. Not above runtime.max_num_seqs times infer.replicas.",
              "default": 1,
              "minimum": 1,
              "maximum": 64
            }
          },
          "required": ["mode"],
          "additionalProperties": false
        },
        "profiles": {
          "type": "object",
          "description": "Settings for types of requests, by name.",
          "maxProperties": 8,
          "propertyNames": {"pattern": "^[a-z0-9_-]{1,48}$"},
          "additionalProperties": {"$ref": "#/definitions/interaction_profile"}
        },
        "model": false
      },
      "allOf": [
        {
          "if": {
            "properties": {"response_protocol": {"const": "public-v1"}},
            "required": ["response_protocol"]
          },
          "then": {
            "properties": {"response_skill_id": {"minLength": 1}},
            "required": ["response_skill_id"]
          }
        },
        {
          "if": {
            "properties": {"action_explanations_enabled": {"const": true}},
            "required": ["action_explanations_enabled"]
          },
          "then": {
            "properties": {"response_protocol": {"const": "public-v1"}},
            "required": ["response_protocol"]
          }
        },
        {
          "if": {
            "properties": {"reasoning_summaries_enabled": {"const": true}},
            "required": ["reasoning_summaries_enabled"]
          },
          "then": {
            "allOf": [
              {
                "properties": {"response_protocol": {"const": "public-v1"}},
                "required": ["response_protocol"]
              },
              {
                "properties": {"thinking_enabled": {"const": true}},
                "required": ["thinking_enabled"]
              }
            ]
          }
        }
      ]
    },
    "model": {
      "type": "object",
      "description": "Model of the plane.",
      "properties": {
        "source": {
          "type": "object",
          "description": "Where the model comes from.",
          "properties": {
            "type": {
              "type": "string",
              "description": "Type of the source.",
              "minLength": 1,
              "examples": ["library", "local", "huggingface", "catalog", "url"]
            },
            "ref": {"type": "string", "description": "Model id, for example Qwen/Qwen3.5-9B."},
            "path": {"type": "string", "description": "Path on the node."},
            "url": {"type": "string", "description": "Address of the file."},
            "urls": {
              "type": "array",
              "description": "Addresses of the file parts.",
              "items": {"type": "string"}
            }
          },
          "required": ["type"],
          "allOf": [
            {
              "if": {
                "properties": {"type": {"enum": ["catalog", "huggingface", "library"]}},
                "required": ["type"]
              },
              "then": {"properties": {"ref": {"minLength": 1}}, "required": ["ref"]}
            },
            {
              "if": {"properties": {"type": {"const": "url"}}, "required": ["type"]},
              "then": {
                "anyOf": [
                  {"properties": {"url": {"minLength": 1}}, "required": ["url"]},
                  {"properties": {"urls": {"minItems": 1}}, "required": ["urls"]}
                ]
              }
            },
            {
              "if": {"properties": {"type": {"const": "local"}}, "required": ["type"]},
              "then": {
                "anyOf": [
                  {"properties": {"path": {"minLength": 1}}, "required": ["path"]},
                  {"properties": {"ref": {"minLength": 1}}, "required": ["ref"]}
                ]
              }
            }
          ]
        },
        "materialization": {
          "type": "object",
          "description": "How the model gets to the plane.",
          "properties": {
            "mode": {
              "type": "string",
              "description": "How the node gets the files. Without this field: reference for a local source with a path, copy for the others.",
              "examples": ["reference", "prepare_on_worker", "copy", "download"]
            },
            "local_path": {"type": "string", "description": "Path of the model on the node."},
            "source_node_name": {"type": "string", "description": "Node that stores the model."},
            "source_paths": {
              "type": "array",
              "description": "Paths on that node.",
              "items": {"type": "string"}
            },
            "source_format": {
              "type": "string",
              "description": "Format of the source, for example gguf."
            },
            "source_quantization": {
              "type": "string",
              "description": "Quantization of the source."
            },
            "desired_output_format": {
              "type": "string",
              "description": "Format that the plane needs."
            },
            "quantization": {
              "type": "string",
              "description": "Quantization that the plane needs. base: no change."
            },
            "keep_source": {
              "type": "boolean",
              "description": "Keep the source after a conversion.",
              "default": true
            },
            "writeback": {
              "type": "object",
              "description": "Store the prepared model in the library.",
              "properties": {
                "enabled": {"type": "boolean", "description": "Store it.", "default": false},
                "if_missing": {
                  "type": "boolean",
                  "description": "Only if the library does not have it.",
                  "default": true
                },
                "target_node_name": {"type": "string", "description": "Node that stores it."}
              }
            }
          },
          "allOf": [
            {
              "if": {
                "properties": {"mode": {"const": "prepare_on_worker"}},
                "required": ["mode"]
              },
              "then": {
                "properties": {
                  "source_node_name": {"minLength": 1},
                  "source_paths": {"minItems": 1}
                },
                "required": ["source_node_name", "source_paths"]
              }
            }
          ]
        },
        "served_model_name": {"type": "string", "description": "Name of the model in the API."},
        "target_filename": {"type": "string", "description": "File name on the node."},
        "sha256": {"type": "string", "description": "SHA-256 of the file."}
      },
      "required": ["source"],
      "allOf": [
        {
          "if": {
            "properties": {
              "materialization": {
                "properties": {"mode": {"const": "prepare_on_worker"}},
                "required": ["mode"]
              }
            },
            "required": ["materialization"]
          },
          "then": {
            "properties": {"source": {"properties": {"type": {"enum": ["library", "local"]}}}}
          }
        },
        {
          "if": {
            "properties": {
              "materialization": {
                "properties": {"mode": {"const": "reference"}},
                "required": ["mode"]
              }
            },
            "required": ["materialization"]
          },
          "then": {
            "anyOf": [
              {
                "properties": {
                  "materialization": {
                    "properties": {"local_path": {"minLength": 1}},
                    "required": ["local_path"]
                  }
                }
              },
              {
                "properties": {
                  "source": {"properties": {"path": {"minLength": 1}}, "required": ["path"]}
                }
              }
            ]
          }
        }
      ]
    },
    "runtime": {
      "type": "object",
      "description": "Model server.",
      "properties": {
        "engine": {
          "type": "string",
          "description": "Model server. An llm plane uses llama.cpp or vllm.",
          "minLength": 1,
          "examples": ["llama.cpp", "vllm", "custom"]
        },
        "gpu_backend": {
          "type": "string",
          "description": "GPU backend.",
          "enum": ["cpu", "cuda", "rocm", "vulkan"],
          "default": "cuda"
        },
        "gpu_backend_by_node": {
          "type": "object",
          "description": "GPU backend of single nodes. The nodes are in placement. Another backend than gpu_backend needs llama.cpp and an image in infer.backend_images and worker.backend_images.",
          "additionalProperties": {"type": "string", "enum": ["cpu", "cuda", "rocm", "vulkan"]}
        },
        "workers": {
          "type": "integer",
          "description": "Number of workers. Each worker uses one GPU. A multiple of infer.replicas.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "distributed_backend": {
          "type": "string",
          "description": "How the vLLM workers connect.",
          "examples": ["mp", "ray", "local"]
        },
        "data_parallel_mode": {"const": "off", "description": "Not used. Use infer.replicas."},
        "data_parallel_lb_mode": false,
        "max_model_len": {
          "type": "integer",
          "description": "Context length in tokens. 0: llama_ctx_size.",
          "default": 8192
        },
        "llama_ctx_size": {
          "type": "integer",
          "description": "Context length of llama.cpp. 0: max_model_len.",
          "default": 8192
        },
        "max_num_seqs": {
          "type": "integer",
          "description": "Requests at the same time.",
          "default": 16
        },
        "max_num_batched_tokens": {
          "type": "integer",
          "description": "Tokens of one batch. Only for vLLM.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "gpu_memory_utilization": {
          "type": "number",
          "description": "Part of the GPU memory for the model server.",
          "exclusiveMinimum": 0,
          "maximum": 1,
          "default": 0.9
        },
        "kv_cache_memory_bytes": {
          "type": "integer",
          "description": "Size of the KV cache in bytes. 0: automatic.",
          "minimum": 0
        },
        "tensor_parallel_size": {
          "type": "integer",
          "description": "GPUs that share each layer. Only for vLLM.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "pipeline_parallel_size": {
          "type": "integer",
          "description": "Groups of GPUs that share the layers. Only for vLLM.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "enable_expert_parallel": {
          "type": "boolean",
          "description": "Share the experts of a MoE model. Only for vLLM."
        },
        "enforce_eager": {
          "type": "boolean",
          "description": "Do not compile the model. Only for vLLM.",
          "default": false
        },
        "dtype": {"type": "string", "description": "Data type of the model.", "default": "auto"},
        "tokenizer_mode": {
          "type": "string",
          "description": "Tokenizer of vLLM.",
          "pattern": "^[a-z][a-z0-9_]{0,31}$",
          "default": "auto"
        },
        "quantization": {
          "type": ["string", "null"],
          "description": "Quantization of vLLM.",
          "enum": ["", "auto", "fp8", null]
        },
        "quantization_config": {
          "type": ["string", "null"],
          "description": "File with the quantization settings. Only for vLLM."
        },
        "kv_cache_dtype": {
          "type": "string",
          "description": "Data type of the KV cache. Only for vLLM.",
          "enum": [
            "auto", "fp8", "fp8_e4m3", "fp8_e5m2", "turboquant_3bit_nc", "turboquant_4bit_nc",
            "turboquant_k3v4_nc", "turboquant_k8v4"
          ],
          "default": "auto"
        },
        "calculate_kv_scales": {
          "type": "boolean",
          "description": "Calculate the scales of the KV cache. Only for vLLM."
        },
        "enable_prefix_caching": {
          "type": "boolean",
          "description": "Use the same prefix of requests again.",
          "default": true
        },
        "prefix_match_unit": {
          "type": "integer",
          "description": "Tokens of a prefix step. Above 0 it needs prefix caching. Only for vLLM.",
          "minimum": 0,
          "maximum": 65536
        },
        "speculative_config": {
          "type": "object",
          "description": "Speculative decoding. Empty, or method and num_speculative_tokens.",
          "properties": {
            "method": {"type": "string", "description": "Method, for example mtp."},
            "num_speculative_tokens": {
              "type": "integer",
              "description": "Tokens of one step.",
              "maximum": 2147483647
            }
          },
          "if": {"maxProperties": 0},
          "then": {},
          "else": {
            "properties": {"method": {"minLength": 1}, "num_speculative_tokens": {"minimum": 1}},
            "required": ["method", "num_speculative_tokens"]
          }
        },
        "compilation_config": {
          "type": "object",
          "description": "Compilation settings. Not together with enforce_eager. Only for vLLM."
        },
        "reasoning_parser": {
          "type": "string",
          "description": "Parser of the reasoning. Needed for public-v1 with thinking_enabled. Only for vLLM."
        },
        "reasoning_end_text": {
          "type": "string",
          "description": "One line of text that ends the reasoning. At most 160 bytes.",
          "pattern": "^[^<\\x00-\\x1f\\x7f]+$",
          "maxLength": 160
        },
        "tool_call_parser": {
          "type": "string",
          "description": "Parser of the tool calls. Only for vLLM."
        },
        "enable_auto_tool_choice": {
          "type": "boolean",
          "description": "The model selects the tools. Needs tool_call_parser. Only for vLLM."
        },
        "language_model_only": {
          "type": "boolean",
          "description": "Load only the text part of the model. Only for vLLM."
        },
        "vllm_fp8_scale_artifact": {
          "type": "string",
          "description": "File with the FP8 scales. Only for vLLM."
        },
        "vllm_fp8_scale_policy": {
          "type": "string",
          "description": "Use of the FP8 scales. required needs vllm_fp8_scale_artifact or a TurboQuant KV cache. Only for vLLM.",
          "enum": ["disabled", "prefer", "required"],
          "default": "disabled"
        },
        "vllm_tuned_config_folder": {
          "type": "string",
          "description": "Folder with tuned settings. Only for vLLM."
        },
        "moe_backend": {
          "type": "string",
          "description": "MoE kernels. Only for vLLM.",
          "enum": [
            "auto", "aiter", "cutlass", "deep_gemm", "deep_gemm_mega_moe", "emulation",
            "flashinfer_b12x", "flashinfer_cutedsl", "triton", "triton_unfused",
            "flashinfer_cutlass", "flashinfer_trtllm", "flashinfer_all2allv",
            "deepep_high_throughput", "deepep_low_latency", "pplx"
          ],
          "default": "auto"
        },
        "attention_backend": {
          "type": "string",
          "description": "Attention kernels. Not TRITON_ATTN with a TurboQuant KV cache. Only for vLLM.",
          "default": "auto"
        },
        "gdn_prefill_backend": {
          "type": "string",
          "description": "GDN prefill kernels. Only for vLLM.",
          "enum": ["auto", "flashinfer", "triton", "cutedsl"],
          "default": "auto"
        },
        "flashinfer_sampler": {
          "type": "string",
          "description": "Sampler of FlashInfer. Only for vLLM.",
          "enum": ["auto", "enabled", "disabled"],
          "default": "auto"
        },
        "flashinfer_autotune": {
          "type": "boolean",
          "description": "Tune the FlashInfer kernels. Only for vLLM.",
          "default": true
        },
        "trust_remote_code": {
          "type": "boolean",
          "description": "Run code of the model repository. Only for vLLM.",
          "default": false
        }
      },
      "required": ["engine", "workers"],
      "allOf": [
        {
          "if": {"properties": {"engine": {"const": "vllm"}}, "required": ["engine"]},
          "then": {},
          "else": {
            "description": "Fields that only vLLM accepts.",
            "properties": {
              "max_num_batched_tokens": false,
              "enable_expert_parallel": false,
              "prefix_match_unit": false,
              "compilation_config": {"maxProperties": 0},
              "tokenizer_mode": {"const": "auto"},
              "quantization": {"enum": ["", "auto", null]},
              "quantization_config": {"enum": ["", null]},
              "calculate_kv_scales": {"const": false},
              "reasoning_parser": {"const": ""},
              "tool_call_parser": {"const": ""},
              "enable_auto_tool_choice": {"const": false},
              "language_model_only": {"const": false},
              "vllm_fp8_scale_artifact": {"const": ""},
              "vllm_fp8_scale_policy": {"const": "disabled"},
              "vllm_tuned_config_folder": {"const": ""}
            }
          }
        },
        {
          "if": {"properties": {"engine": {"const": "llama.cpp"}}, "required": ["engine"]},
          "then": {
            "properties": {"speculative_config": {
                "properties": {
                  "draft_family": {"enum": ["qwen4", "muse-glimmer"]},
                  "method": {
                    "enum": [
                      "mtp",
                      "dflash2",
                      "auto"
                    ]
                  }
                },
                "allOf": [
                  {
                    "if": {
                      "properties": {
                        "draft_family": {
                          "const": "muse-glimmer"
                        }
                      },
                      "required": [
                        "draft_family"
                      ]
                    },
                    "then": {
                      "properties": {
                        "method": {
                          "enum": [
                            "auto",
                            "dflash2"
                          ]
                        }
                      }
                    },
                    "else": {
                      "if": {
                        "properties": {
                          "method": {
                            "enum": [
                              "auto",
                              "dflash2"
                            ]
                          }
                        },
                        "required": [
                          "method"
                        ]
                      },
                      "then": {
                        "properties": {
                          "num_speculative_tokens": {
                            "maximum": 7
                          }
                        }
                      }
                    }
                  },
                  {
                    "if": {
                      "properties": {
                        "method": {
                          "enum": [
                            "dflash2",
                            "auto"
                          ]
                        }
                      },
                      "required": [
                        "method"
                      ]
                    },
                    "then": {
                      "properties": {
                        "num_speculative_tokens": {"maximum": 15},
                        "draft_file": {
                          "type": "string",
                          "pattern": "^[A-Za-z0-9_-][A-Za-z0-9_.-]*\\.gguf(?![\\s\\S])",
                          "description": "Filename of the draft model in /naim/shared/drafts."
                        }
                      },
                      "required": [
                        "draft_file"
                      ]
                    }
                  },
                  {
                    "if": {
                      "properties": {
                        "method": {
                          "const": "auto"
                        }
                      },
                      "required": [
                        "method"
                      ]
                    },
                    "then": {
                      "properties": {
                        "replica_profiles": {
                          "type": "array",
                          "minItems": 2,
                          "items": {
                            "enum": [
                              "gb10",
                              "rtx_pro_6000",
                              "strix_halo",
                              "generic"
                            ]
                          },
                          "contains": {
                            "enum": [
                              "gb10",
                              "rtx_pro_6000",
                              "strix_halo"
                            ]
                          },
                          "description": "One profile per infer replica, in replica order."
                        }
                      },
                      "required": [
                        "replica_profiles"
                      ]
                    }
                  }
                ]
            }}
          },
          "else": {
            "properties": {
              "gpu_backend": {"enum": ["cpu", "cuda", "rocm"]},
              "gpu_backend_by_node": {"additionalProperties": {"enum": ["cpu", "cuda", "rocm"]}}
            }
          }
        },
        {
          "if": {
            "properties": {"engine": {"enum": ["llama.cpp", "vllm"]}},
            "required": ["engine"]
          },
          "then": {},
          "else": {
            "properties": {
              "enable_prefix_caching": false,
              "speculative_config": {"maxProperties": 0}
            }
          }
        },
        {
          "if": {
            "properties": {"enable_auto_tool_choice": {"const": true}},
            "required": ["enable_auto_tool_choice"]
          },
          "then": {
            "properties": {"tool_call_parser": {"minLength": 1}},
            "required": ["tool_call_parser"]
          }
        },
        {
          "if": {
            "allOf": [
              {"properties": {"engine": {"const": "vllm"}}, "required": ["engine"]},
              {
                "properties": {"kv_cache_dtype": {"pattern": "^turboquant_"}},
                "required": ["kv_cache_dtype"]
              }
            ]
          },
          "then": {"properties": {"attention_backend": {"not": {"const": "TRITON_ATTN"}}}}
        },
        {
          "if": {
            "properties": {"enable_prefix_caching": {"const": false}},
            "required": ["enable_prefix_caching"]
          },
          "then": {"properties": {"prefix_match_unit": {"maximum": 0}}}
        },
        {
          "if": {"properties": {"enforce_eager": {"const": true}}, "required": ["enforce_eager"]},
          "then": {"properties": {"compilation_config": {"maxProperties": 0}}}
        }
      ]
    },
    "infer": {
      "type": "object",
      "description": "Inference service.",
      "properties": {
        "enabled": {
          "type": "boolean",
          "description": "The service runs. Without this field: on for an llm plane and for llama.cpp."
        },
        "replicas": {
          "type": "integer",
          "description": "Copies of llama.cpp. runtime.workers is a multiple of it.",
          "minimum": 1,
          "maximum": 2147483647
        },
        "backend_images": {"$ref": "#/definitions/backend_images"},
        "image": {"type": "string", "description": "Container image."},
        "start": {"$ref": "#/definitions/start"},
        "env": {"$ref": "#/definitions/environment"},
        "publish": {"$ref": "#/definitions/ports"},
        "storage": {"$ref": "#/definitions/storage"},
        "node": false,
        "volumes": false
      }
    },
    "worker": {
      "type": "object",
      "description": "GPU workers.",
      "properties": {
        "backend_images": {"$ref": "#/definitions/backend_images"},
        "gpu_device": {
          "type": "string",
          "description": "GPU of all workers, for example 0. Not together with gpu_devices."
        },
        "gpu_devices": {
          "type": "array",
          "description": "One GPU for each worker.",
          "items": {"type": "string", "minLength": 1}
        },
        "image": {"type": "string", "description": "Container image."},
        "start": {"$ref": "#/definitions/start"},
        "env": {"$ref": "#/definitions/environment"},
        "publish": {"$ref": "#/definitions/ports"},
        "storage": {"$ref": "#/definitions/storage"},
        "node": false,
        "volumes": false,
        "assignments": false
      },
      "not": {"required": ["gpu_device", "gpu_devices"]}
    },
    "placement": {
      "type": "object",
      "description": "Nodes of the plane.",
      "properties": {
        "execution_node": {
          "type": "string",
          "description": "Node of the plane services.",
          "minLength": 1
        },
        "worker_nodes": {
          "type": "array",
          "description": "One node for each worker. The workers of vLLM run on execution_node. The workers of one llama.cpp replica run on one node.",
          "items": {"type": "string", "minLength": 1}
        },
        "services": {
          "type": "object",
          "description": "Nodes of single services. The others run on execution_node.",
          "properties": {
            "app": {"type": "string", "description": "Node of the application.", "minLength": 1},
            "skills": {
              "type": "string",
              "description": "Node of the Skills service.",
              "minLength": 1
            },
            "office": {"type": "string", "description": "Node of the office.", "minLength": 1}
          },
          "additionalProperties": false
        },
        "app_host": {
          "type": "object",
          "description": "Server outside of NAIM for the application. Needs a key or a password.",
          "properties": {
            "address": {
              "type": "string",
              "description": "Address of the server.",
              "minLength": 1
            },
            "ssh_key_path": {"type": "string", "description": "SSH key on the controller."},
            "username": {"type": "string", "description": "User name."},
            "password": {"type": "string", "description": "Password."}
          },
          "required": ["address"],
          "oneOf": [
            {
              "properties": {
                "ssh_key_path": {"minLength": 1},
                "username": {"maxLength": 0},
                "password": {"maxLength": 0}
              },
              "required": ["ssh_key_path"]
            },
            {
              "properties": {
                "username": {"minLength": 1},
                "password": {"minLength": 1},
                "ssh_key_path": {"maxLength": 0}
              },
              "required": ["username", "password"]
            }
          ]
        },
        "primary_node": false
      },
      "required": ["execution_node"],
      "not": {
        "required": ["services", "app_host"],
        "properties": {"services": {"required": ["app"]}}
      }
    },
    "network": {
      "type": "object",
      "description": "Addresses of the plane.",
      "properties": {
        "gateway_port": {
          "type": "integer",
          "description": "Port of the plane API.",
          "default": 80
        },
        "inference_port": {
          "type": "integer",
          "description": "Port of the model server.",
          "default": 8000
        },
        "rendezvous_port": {
          "type": "integer",
          "description": "Port for the connection of the workers.",
          "default": 29500
        },
        "server_name": {
          "type": "string",
          "description": "Host name of the plane.",
          "default": "_"
        },
        "listen_host": {
          "type": "string",
          "description": "Address that the gateway uses.",
          "default": "0.0.0.0"
        }
      }
    },
    "features": {
      "type": "object",
      "description": "Optional functions of the plane.",
      "properties": {
        "maglev_service": {
          "type": "object",
          "description": "Maglev Service in the plane.",
          "properties": {
            "enabled": {"type": "boolean", "description": "The service runs.", "default": false},
            "image": {
              "type": "string",
              "description": "Container image.",
              "default": "naim/maglev-service:dev"
            },
            "command": {"type": "string", "description": "Command line."},
            "model_base_url": {
              "type": "string",
              "description": "Address of the model, if the application is on another node."
            },
            "ttl_seconds": {
              "type": "integer",
              "description": "Time that the answer of the service is valid.",
              "default": 120,
              "minimum": 1,
              "maximum": 2147483647
            },
            "model_family": {"type": "string", "description": "Family of the model."},
            "runtime_profile": {"type": "string", "description": "Name of the runtime."},
            "modalities": {
              "type": "string",
              "description": "Modalities of the model.",
              "default": "text"
            },
            "active_modalities": {
              "type": "string",
              "description": "Modalities in use.",
              "default": "text"
            },
            "vision_available": {
              "type": "boolean",
              "description": "The model can read images.",
              "default": false
            },
            "vision_enabled": {
              "type": "boolean",
              "description": "Images are in use.",
              "default": false
            },
            "image_payload_limit_bytes": {
              "type": "integer",
              "description": "Limit of an image.",
              "default": 0
            },
            "video_payload_limit_bytes": {
              "type": "integer",
              "description": "Limit of a video.",
              "default": 0
            },
            "visual_context_window": {
              "type": "integer",
              "description": "Context for images.",
              "default": 0
            }
          }
        },
        "turboquant": {
          "type": "object",
          "description": "Small KV cache. Needs llama.cpp or vLLM, and no Vulkan.",
          "properties": {
            "enabled": {"type": "boolean", "description": "Use it.", "default": false},
            "cache_type_k": {"type": "string", "description": "Type of the keys."},
            "cache_type_v": {"type": "string", "description": "Type of the values."}
          },
          "if": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]},
          "then": {
            "properties": {
              "cache_type_k": {"enum": ["f16", "turbo3", "turbo4"]},
              "cache_type_v": {"enum": ["f16", "turbo3", "turbo4"]}
            }
          }
        },
        "context_compression": {
          "type": "object",
          "description": "Make long conversations shorter.",
          "properties": {
            "enabled": {"type": "boolean", "description": "Use it.", "default": false},
            "mode": {
              "type": "string",
              "description": "Only auto.",
              "enum": ["auto"],
              "default": "auto"
            },
            "target": {
              "type": "string",
              "description": "What becomes shorter.",
              "enum": ["dialog_and_knowledge"],
              "default": "dialog_and_knowledge"
            },
            "memory_priority": {
              "type": "string",
              "description": "What stays longer.",
              "enum": ["balanced"],
              "default": "balanced"
            }
          }
        },
        "tool_disclosure": {
          "type": "object",
          "description": "Show the tools to the model in steps.",
          "properties": {
            "enabled": {"type": "boolean", "description": "Use it.", "default": false},
            "minimum_schema_bytes": {
              "type": "integer",
              "description": "Size of the tool schemas in bytes that starts it.",
              "default": 12288,
              "minimum": 1024,
              "maximum": 1048576
            }
          }
        },
        "secured_connection": {
          "type": "object",
          "description": "Only named users can open the plane.",
          "properties": {
            "enabled": {"type": "boolean", "description": "Use it.", "default": false},
            "user_ids": {
              "type": "array",
              "description": "Ids of the users.",
              "items": {"type": "string", "minLength": 1},
              "uniqueItems": true
            }
          },
          "if": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]},
          "then": {"properties": {"user_ids": {"minItems": 1}}, "required": ["user_ids"]}
        },
        "voice_listener": {
          "type": "object",
          "description": "Speech to text.",
          "properties": {
            "enabled": {"type": "boolean", "description": "The service runs.", "default": false},
            "image": {"type": "string", "description": "Container image."},
            "start": {"$ref": "#/definitions/start"},
            "env": {"$ref": "#/definitions/environment"},
            "publish": {"$ref": "#/definitions/ports"},
            "storage": {"$ref": "#/definitions/storage"},
            "language": {
              "type": "string",
              "description": "Language, or auto.",
              "default": "auto"
            },
            "wake_phrase": {
              "type": "string",
              "description": "Words that start the listening.",
              "default": "Hey Naim"
            },
            "model": {
              "type": "object",
              "description": "Whisper model.",
              "properties": {
                "name": {
                  "type": "string",
                  "description": "Name of the model.",
                  "default": "whisper"
                },
                "source": {"$ref": "#/definitions/library_source"},
                "mount_path": {
                  "type": "string",
                  "description": "Absolute path in the container.",
                  "pattern": "^/[^\\x00-\\x1f\\x7f]*$",
                  "examples": ["/models/whisper/model.bin"]
                },
                "env": {
                  "type": "string",
                  "description": "Environment variable that gets the path.",
                  "pattern": "^([A-Za-z_][A-Za-z0-9_]*)?$",
                  "default": "WHISPER_MODEL_PATH"
                },
                "required": {
                  "type": "boolean",
                  "description": "The service does not start without the model.",
                  "default": true
                }
              },
              "required": ["source", "mount_path"]
            }
          },
          "if": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]},
          "then": {"properties": {"wake_phrase": {"minLength": 1}}, "required": ["model"]}
        },
        "voice_maker": {
          "type": "object",
          "description": "Text to speech.",
          "properties": {
            "enabled": {"type": "boolean", "description": "The service runs.", "default": false},
            "image": {"type": "string", "description": "Container image."},
            "start": {"$ref": "#/definitions/start"},
            "env": {"$ref": "#/definitions/environment"},
            "publish": {"$ref": "#/definitions/ports"},
            "storage": {"$ref": "#/definitions/storage"},
            "language": {"type": "string", "description": "Language.", "default": "ru"},
            "model": {
              "type": "object",
              "description": "Speech model.",
              "properties": {
                "name": {
                  "type": "string",
                  "description": "Name of the model.",
                  "default": "qwen3-tts"
                },
                "source": {"$ref": "#/definitions/library_source"},
                "mount_path": {
                  "type": "string",
                  "description": "Absolute path in the container.",
                  "pattern": "^/[^\\x00-\\x1f\\x7f]*$",
                  "examples": ["/models/qwen3-tts"]
                },
                "env": {
                  "type": "string",
                  "description": "Environment variable that gets the path.",
                  "pattern": "^([A-Za-z_][A-Za-z0-9_]*)?$",
                  "default": "QWEN3_TTS_MODEL_PATH"
                },
                "required": {
                  "type": "boolean",
                  "description": "The service does not start without the model.",
                  "default": true
                }
              },
              "required": ["source", "mount_path"]
            },
            "engine": {
              "type": "string",
              "description": "Speech engine.",
              "enum": ["qwen3-tts-vllm-omni"],
              "default": "qwen3-tts-vllm-omni"
            },
            "voice_profile": {
              "type": "string",
              "description": "Voice.",
              "minLength": 1,
              "default": "female-neutral-v1"
            },
            "supported_languages": {
              "type": "array",
              "description": "Languages of the voice.",
              "items": {"type": "string", "minLength": 1},
              "minItems": 1,
              "default": ["ru", "en", "de"]
            },
            "prewarm": {
              "type": "boolean",
              "description": "Prepare the model at the start.",
              "default": true
            },
            "prewarm_profile": {
              "type": "string",
              "description": "Size of the preparation.",
              "enum": ["short", "representative"],
              "default": "representative"
            },
            "codec_chunk_frames": {
              "type": "integer",
              "description": "Frames of a sound part.",
              "default": 8,
              "minimum": 1,
              "maximum": 100
            },
            "initial_codec_chunk_frames": {
              "type": "integer",
              "description": "Frames of the first part. Not above codec_chunk_frames.",
              "default": 1,
              "minimum": 1,
              "maximum": 100
            },
            "codec_chunk_ramp": {
              "type": "array",
              "description": "Frames of the first parts. Not above codec_chunk_frames.",
              "items": {"type": "integer", "minimum": 1, "maximum": 2147483647},
              "minItems": 1,
              "default": [1, 2, 4, 8]
            },
            "codec_left_context_frames": {
              "type": "integer",
              "description": "Frames before a part.",
              "default": 72,
              "minimum": 1,
              "maximum": 4096
            },
            "active_stream_window": {
              "type": "integer",
              "description": "Streams at the same time.",
              "default": 2,
              "minimum": 1,
              "maximum": 16
            },
            "max_num_seqs": {
              "type": "integer",
              "description": "Requests at the same time.",
              "default": 4,
              "minimum": 1,
              "maximum": 128
            },
            "stage_kv_cache_memory_mb": {
              "type": "object",
              "description": "KV cache of each stage in MiB.",
              "propertyNames": {"pattern": "^[0-9]+$"},
              "additionalProperties": {"type": "integer", "minimum": 256, "maximum": 65536}
            },
            "format": {"type": "string", "description": "Sound format.", "default": "pcm_s16le"}
          },
          "if": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]},
          "then": {"required": ["model"]}
        }
      }
    },
    "office": {
      "type": "object",
      "description": "Office of agents.",
      "properties": {
        "enabled": {"type": "boolean", "description": "The office runs.", "default": false},
        "image": {"type": "string", "description": "Container image.", "minLength": 1},
        "orchestrator": {
          "type": "object",
          "description": "Agent that plans.",
          "properties": {
            "prompt": {
              "type": "string",
              "description": "Instructions. At most 8000 bytes.",
              "maxLength": 8000
            }
          },
          "additionalProperties": false
        },
        "limits": {
          "type": "object",
          "description": "Limits of the work.",
          "properties": {
            "max_agents": {
              "type": "integer",
              "description": "Agents of the office. Not below the sum of roles[].agents and the agents without a role.",
              "default": 8,
              "minimum": 1,
              "maximum": 32
            },
            "max_active_workers": {
              "type": "integer",
              "description": "Agents that work at the same time. Not above max_agents.",
              "default": 4,
              "minimum": 1,
              "maximum": 16
            },
            "goal_token_budget": {
              "type": "integer",
              "description": "Tokens of a goal.",
              "default": 200000,
              "minimum": 1000,
              "maximum": 10000000
            },
            "lease_seconds": {
              "type": "integer",
              "description": "Time of a task without a message.",
              "default": 300,
              "minimum": 30,
              "maximum": 3600
            },
            "max_turns": {
              "type": "integer",
              "description": "Model calls of a task.",
              "default": 8,
              "minimum": 1,
              "maximum": 64
            },
            "max_messages_per_task": {
              "type": "integer",
              "description": "Messages of a task.",
              "default": 40,
              "minimum": 1,
              "maximum": 500
            },
            "loop_message_limit": {
              "type": "integer",
              "description": "Same messages that stop a loop.",
              "default": 8,
              "minimum": 2,
              "maximum": 100
            },
            "max_tasks_per_goal": {
              "type": "integer",
              "description": "Tasks of a goal.",
              "default": 8,
              "minimum": 1,
              "maximum": 32
            },
            "max_rounds": {
              "type": "integer",
              "description": "Planning rounds of a goal.",
              "default": 2,
              "minimum": 1,
              "maximum": 8
            },
            "max_output_tokens": {
              "type": "integer",
              "description": "Tokens of a model answer.",
              "default": 4096,
              "minimum": 64,
              "maximum": 32768
            },
            "goal_max_age_seconds": {
              "type": "integer",
              "description": "Age that closes a goal. 0: never.",
              "default": 0,
              "minimum": 0,
              "maximum": 2592000
            },
            "approval_ttl_seconds": {
              "type": "integer",
              "description": "Age that closes an approval. 0: never.",
              "default": 86400,
              "minimum": 0,
              "maximum": 2592000
            },
            "question_ttl_seconds": {
              "type": "integer",
              "description": "Age that closes a question. 0: never.",
              "default": 86400,
              "minimum": 0,
              "maximum": 2592000
            }
          },
          "additionalProperties": false
        },
        "policies": {
          "type": "object",
          "description": "Calls that need no approval.",
          "properties": {
            "external": {
              "type": "object",
              "description": "Rules for tools with this effect.",
              "properties": {
                "allow": {
                  "type": "array",
                  "description": "Calls that need no approval.",
                  "items": {
                    "type": "object",
                    "properties": {
                      "tool": {
                        "type": "string",
                        "description": "Tool of office.tools with this effect."
                      },
                      "arguments": {
                        "type": "object",
                        "description": "Permitted text values of the arguments.",
                        "additionalProperties": {
                          "type": "array",
                          "items": {"type": "string"},
                          "minItems": 1
                        }
                      }
                    },
                    "required": ["tool"],
                    "additionalProperties": false
                  },
                  "maxItems": 64
                }
              },
              "additionalProperties": false
            },
            "dangerous": {
              "type": "object",
              "description": "Rules for tools with this effect.",
              "properties": {
                "allow": {
                  "type": "array",
                  "description": "Calls that need no approval.",
                  "items": {
                    "type": "object",
                    "properties": {
                      "tool": {
                        "type": "string",
                        "description": "Tool of office.tools with this effect."
                      },
                      "arguments": {
                        "type": "object",
                        "description": "Permitted text values of the arguments.",
                        "additionalProperties": {
                          "type": "array",
                          "items": {"type": "string"},
                          "minItems": 1
                        }
                      }
                    },
                    "required": ["tool"],
                    "additionalProperties": false
                  },
                  "maxItems": 64
                }
              },
              "additionalProperties": false
            }
          },
          "additionalProperties": false
        },
        "roles": {
          "type": "array",
          "description": "Roles of the agents.",
          "items": {
            "type": "object",
            "properties": {
              "name": {
                "type": "string",
                "description": "Name, unique in the office.",
                "pattern": "^[a-z0-9][a-z0-9_-]{0,47}$",
                "not": {"enum": ["universal", "knowledge-curator", "skill-auditor"]}
              },
              "prompt": {
                "type": "string",
                "description": "Instructions. At most 8000 bytes.",
                "minLength": 1,
                "maxLength": 8000
              },
              "tools": {
                "type": "array",
                "description": "Tools of office.tools.",
                "items": {"type": "string"}
              },
              "priority": {
                "type": "integer",
                "description": "0 is the most important role.",
                "minimum": 0,
                "maximum": 100
              },
              "agents": {
                "type": "integer",
                "description": "Fixed number of agents.",
                "minimum": 1,
                "maximum": 16
              }
            },
            "required": ["name", "prompt"],
            "additionalProperties": false
          },
          "maxItems": 16
        },
        "rooms": {
          "type": "array",
          "description": "Rooms of the office.",
          "items": {
            "type": "object",
            "properties": {
              "name": {
                "type": "string",
                "description": "Name, unique in the office.",
                "pattern": "^[A-Za-z0-9][A-Za-z0-9 _-]{0,31}$"
              },
              "tools": {
                "type": "array",
                "description": "Tools of office.tools.",
                "items": {"type": "string"}
              }
            },
            "required": ["name"],
            "additionalProperties": false
          },
          "maxItems": 16
        },
        "tools": {
          "type": "object",
          "description": "Tools of the agents, by name.",
          "maxProperties": 64,
          "propertyNames": {
            "pattern": "^[a-z0-9][a-z0-9_-]{0,47}$",
            "not": {"pattern": "^naim_"}
          },
          "additionalProperties": {
            "type": "object",
            "properties": {
              "effect": {
                "type": "string",
                "description": "What a call can change.",
                "enum": ["read", "internal", "knowledge_write", "external", "dangerous"]
              },
              "description": {
                "type": "string",
                "description": "Text for the model. At most 1000 bytes.",
                "maxLength": 1000
              },
              "parameters": {"type": "object", "description": "JSON Schema of the arguments."},
              "risk": {
                "type": "string",
                "description": "normal: the user approves the calls as a group.",
                "enum": ["high", "normal"]
              }
            },
            "required": ["effect"],
            "additionalProperties": false
          }
        },
        "agents": {
          "type": "array",
          "description": "Description of single agents.",
          "items": {
            "type": "object",
            "properties": {
              "text": {
                "type": "string",
                "description": "Free text about the agent. At most 2000 bytes.",
                "minLength": 1,
                "maxLength": 2000
              },
              "role": {
                "type": "string",
                "description": "Role with a fixed number of agents. A role does not have more entries here than roles[].agents. Empty: universal."
              }
            },
            "required": ["text"],
            "additionalProperties": false
          },
          "maxItems": 16
        },
        "reflection": {
          "type": "object",
          "description": "Regular review of the knowledge and the Skills.",
          "properties": {
            "enabled": {"type": "boolean", "description": "Use it.", "default": true},
            "knowledge_interval_seconds": {
              "type": "integer",
              "description": "Time between two reviews of the knowledge. 0: off.",
              "default": 86400,
              "anyOf": [{"const": 0}, {"minimum": 600, "maximum": 2592000}]
            },
            "skills_interval_seconds": {
              "type": "integer",
              "description": "Time between two reviews of the Skills. 0: off.",
              "default": 86400,
              "anyOf": [{"const": 0}, {"minimum": 600, "maximum": 2592000}]
            }
          },
          "additionalProperties": false
        }
      },
      "additionalProperties": false
    },
    "skills": {
      "type": "object",
      "description": "Skills service.",
      "properties": {
        "enabled": {"type": "boolean", "description": "The service runs.", "default": false},
        "factory_skill_ids": {
          "type": "array",
          "description": "Skills of the plane. Needs enabled.",
          "items": {"type": "string", "minLength": 1},
          "uniqueItems": true
        },
        "image": {"type": "string", "description": "Container image."},
        "start": {"$ref": "#/definitions/start"},
        "env": {"$ref": "#/definitions/environment"},
        "publish": {"$ref": "#/definitions/ports"},
        "storage": {"$ref": "#/definitions/storage"},
        "node": false,
        "volumes": false,
        "programs": {
          "type": "object",
          "description": "Programs of the Skills.",
          "properties": {
            "enabled": {
              "type": "boolean",
              "description": "Run programs. Needs skills.enabled.",
              "default": false
            },
            "runner_image": {
              "type": "string",
              "description": "Image of the runner.",
              "minLength": 1,
              "default": "naim/skill-runner:dev"
            },
            "model_authoring": {
              "type": "object",
              "description": "Programs that the model writes.",
              "properties": {
                "enabled": {"type": "boolean", "description": "Permit it.", "default": true},
                "allowed_effects": {
                  "type": "array",
                  "description": "What these programs can do.",
                  "items": {"type": "string", "enum": ["read", "write", "network", "device"]},
                  "uniqueItems": true,
                  "default": ["read", "device"]
                },
                "max_call_tokens": {
                  "type": "integer",
                  "description": "Tokens of a call.",
                  "default": 8192,
                  "minimum": 1024,
                  "maximum": 16384
                }
              },
              "additionalProperties": false
            },
            "services": {
              "type": "array",
              "description": "Services that a program can call.",
              "items": {
                "type": "object",
                "properties": {
                  "name": {
                    "type": "string",
                    "description": "Name, unique in the plane.",
                    "pattern": "^[a-z0-9]([a-z0-9-]{0,62})$"
                  },
                  "url": {
                    "type": "string",
                    "description": "http address without a query. At most 512 bytes.",
                    "pattern": "^http://[^ \\t\\r\\n?#]*$",
                    "maxLength": 512
                  }
                },
                "required": ["name", "url"],
                "additionalProperties": false
              },
              "maxItems": 8
            }
          },
          "additionalProperties": false
        }
      },
      "if": {"properties": {"enabled": {"const": true}}, "required": ["enabled"]},
      "then": {},
      "else": {
        "properties": {
          "factory_skill_ids": false,
          "programs": {"properties": {"enabled": {"const": false}}}
        }
      }
    },
    "webgateway": {
      "type": "object",
      "description": "Web access of the plane.",
      "properties": {
        "enabled": {"type": "boolean", "description": "The service runs.", "default": false},
        "image": {"type": "string", "description": "Container image."},
        "start": {"$ref": "#/definitions/start"},
        "env": {"$ref": "#/definitions/environment"},
        "publish": {
          "type": "array",
          "description": "Ports on the loopback address of the node.",
          "items": {
            "type": "object",
            "properties": {
              "host_ip": {
                "type": "string",
                "description": "Loopback address.",
                "enum": ["", "127.0.0.1", "::1"],
                "default": "127.0.0.1"
              },
              "host_port": {"type": "integer", "description": "Port on the node."},
              "container_port": {"type": "integer", "description": "Port in the container."}
            }
          }
        },
        "storage": {"$ref": "#/definitions/storage"},
        "node": false,
        "volumes": false,
        "outbound_broker": {
          "type": "object",
          "description": "Service that opens the connections to the internet.",
          "properties": {
            "enabled": {"type": "boolean", "description": "Use it.", "default": false},
            "image": {
              "type": "string",
              "description": "Container image.",
              "minLength": 1,
              "default": "naim/outbound-broker:dev"
            }
          },
          "additionalProperties": false
        },
        "policy": {
          "type": "object",
          "description": "Rules of the web access.",
          "properties": {
            "cef_enabled": {
              "type": "boolean",
              "description": "Use the browser engine.",
              "default": true
            },
            "browser_session_enabled": {
              "type": "boolean",
              "description": "Permit browser sessions.",
              "default": false
            },
            "rendered_browser_enabled": {
              "type": "boolean",
              "description": "Show the pages.",
              "default": true
            },
            "login_enabled": {
              "type": "boolean",
              "description": "Permit a login.",
              "default": false
            },
            "response_review_enabled": {
              "type": "boolean",
              "description": "Check the answers.",
              "default": true
            },
            "policy_version": {
              "type": "string",
              "description": "Version of the rules.",
              "default": "webgateway-v1"
            },
            "allowed_domains": {
              "type": "array",
              "description": "Only these domains. Empty: all.",
              "items": {"type": "string", "minLength": 1},
              "uniqueItems": true
            },
            "blocked_domains": {
              "type": "array",
              "description": "Never these domains.",
              "items": {"type": "string", "minLength": 1},
              "uniqueItems": true
            },
            "blocked_targets": {
              "type": "array",
              "description": "Never these targets.",
              "items": {"type": "string", "minLength": 1},
              "uniqueItems": true
            },
            "max_search_results": {
              "type": "integer",
              "description": "Results of a search.",
              "default": 8,
              "minimum": 1,
              "maximum": 2147483647
            },
            "max_fetch_bytes": {
              "type": "integer",
              "description": "Size of a page in bytes.",
              "default": 262144,
              "minimum": 1,
              "maximum": 2147483647
            },
            "max_browser_sessions": {
              "type": "integer",
              "description": "Browser sessions.",
              "default": 16,
              "minimum": 1,
              "maximum": 256
            },
            "browser_session_idle_timeout_seconds": {
              "type": "integer",
              "description": "Time that closes an unused session.",
              "default": 900,
              "minimum": 30,
              "maximum": 86400
            }
          }
        }
      }
    },
    "knowledge": {
      "type": "object",
      "description": "Knowledge Vault of the plane.",
      "properties": {
        "enabled": {"type": "boolean", "description": "Use it.", "default": false},
        "service_id": {
          "type": "string",
          "description": "Knowledge Vault.",
          "default": "kv_default"
        },
        "selection_mode": {
          "type": "string",
          "description": "Only latest.",
          "enum": ["latest"],
          "default": "latest"
        },
        "selected_knowledge_ids": {
          "type": "array",
          "description": "Records of the Knowledge Vault that the plane can read in addition to its own.",
          "items": {"type": "string"}
        },
        "context_policy": {
          "type": "object",
          "description": "Knowledge in a request.",
          "properties": {
            "include_graph": {
              "type": "boolean",
              "description": "Add related knowledge.",
              "default": true
            },
            "max_graph_depth": {
              "type": "integer",
              "description": "Steps in the graph.",
              "default": 1,
              "minimum": 0,
              "maximum": 2
            },
            "token_budget": {
              "type": "integer",
              "description": "Tokens of the knowledge.",
              "default": 12000,
              "minimum": 1,
              "maximum": 2147483647
            }
          }
        }
      }
    },
    "resources": {
      "type": "object",
      "description": "Resources of the services.",
      "properties": {
        "worker": {"$ref": "#/definitions/worker_resources"},
        "voice_module": {"$ref": "#/definitions/voice_listener_resources"},
        "voice_listener": {"$ref": "#/definitions/voice_listener_resources"},
        "voice_maker": {"$ref": "#/definitions/voice_maker_resources"},
        "shared_disk_gb": {
          "type": "integer",
          "description": "Size of the shared disk in GB.",
          "default": 40
        }
      }
    },
    "member_runtime": {
      "type": "object",
      "description": "Changes of runtime for this model. null removes an optional field of the plane.",
      "properties": {
        "engine": {"$ref": "#/definitions/runtime/properties/engine"},
        "gpu_backend": {
          "anyOf": [{"$ref": "#/definitions/runtime/properties/gpu_backend"}, {"type": "null"}]
        },
        "gpu_backend_by_node": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/gpu_backend_by_node"},
            {"type": "null"}
          ]
        },
        "workers": {"$ref": "#/definitions/runtime/properties/workers"},
        "distributed_backend": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/distributed_backend"},
            {"type": "null"}
          ]
        },
        "data_parallel_mode": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/data_parallel_mode"},
            {"type": "null"}
          ]
        },
        "data_parallel_lb_mode": false,
        "max_model_len": {
          "anyOf": [{"$ref": "#/definitions/runtime/properties/max_model_len"}, {"type": "null"}]
        },
        "llama_ctx_size": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/llama_ctx_size"},
            {"type": "null"}
          ]
        },
        "max_num_seqs": {
          "anyOf": [{"$ref": "#/definitions/runtime/properties/max_num_seqs"}, {"type": "null"}]
        },
        "max_num_batched_tokens": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/max_num_batched_tokens"},
            {"type": "null"}
          ]
        },
        "gpu_memory_utilization": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/gpu_memory_utilization"},
            {"type": "null"}
          ]
        },
        "kv_cache_memory_bytes": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/kv_cache_memory_bytes"},
            {"type": "null"}
          ]
        },
        "tensor_parallel_size": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/tensor_parallel_size"},
            {"type": "null"}
          ]
        },
        "pipeline_parallel_size": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/pipeline_parallel_size"},
            {"type": "null"}
          ]
        },
        "enable_expert_parallel": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/enable_expert_parallel"},
            {"type": "null"}
          ]
        },
        "enforce_eager": {
          "anyOf": [{"$ref": "#/definitions/runtime/properties/enforce_eager"}, {"type": "null"}]
        },
        "dtype": {
          "anyOf": [{"$ref": "#/definitions/runtime/properties/dtype"}, {"type": "null"}]
        },
        "tokenizer_mode": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/tokenizer_mode"},
            {"type": "null"}
          ]
        },
        "quantization": {
          "anyOf": [{"$ref": "#/definitions/runtime/properties/quantization"}, {"type": "null"}]
        },
        "quantization_config": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/quantization_config"},
            {"type": "null"}
          ]
        },
        "kv_cache_dtype": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/kv_cache_dtype"},
            {"type": "null"}
          ]
        },
        "calculate_kv_scales": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/calculate_kv_scales"},
            {"type": "null"}
          ]
        },
        "enable_prefix_caching": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/enable_prefix_caching"},
            {"type": "null"}
          ]
        },
        "prefix_match_unit": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/prefix_match_unit"},
            {"type": "null"}
          ]
        },
        "speculative_config": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/speculative_config"},
            {"type": "null"}
          ]
        },
        "compilation_config": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/compilation_config"},
            {"type": "null"}
          ]
        },
        "reasoning_parser": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/reasoning_parser"},
            {"type": "null"}
          ]
        },
        "reasoning_end_text": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/reasoning_end_text"},
            {"type": "null"}
          ]
        },
        "tool_call_parser": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/tool_call_parser"},
            {"type": "null"}
          ]
        },
        "enable_auto_tool_choice": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/enable_auto_tool_choice"},
            {"type": "null"}
          ]
        },
        "language_model_only": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/language_model_only"},
            {"type": "null"}
          ]
        },
        "vllm_fp8_scale_artifact": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/vllm_fp8_scale_artifact"},
            {"type": "null"}
          ]
        },
        "vllm_fp8_scale_policy": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/vllm_fp8_scale_policy"},
            {"type": "null"}
          ]
        },
        "vllm_tuned_config_folder": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/vllm_tuned_config_folder"},
            {"type": "null"}
          ]
        },
        "moe_backend": {
          "anyOf": [{"$ref": "#/definitions/runtime/properties/moe_backend"}, {"type": "null"}]
        },
        "attention_backend": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/attention_backend"},
            {"type": "null"}
          ]
        },
        "gdn_prefill_backend": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/gdn_prefill_backend"},
            {"type": "null"}
          ]
        },
        "flashinfer_sampler": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/flashinfer_sampler"},
            {"type": "null"}
          ]
        },
        "flashinfer_autotune": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/flashinfer_autotune"},
            {"type": "null"}
          ]
        },
        "trust_remote_code": {
          "anyOf": [
            {"$ref": "#/definitions/runtime/properties/trust_remote_code"},
            {"type": "null"}
          ]
        }
      }
    },
    "member_infer": {
      "type": "object",
      "description": "Changes of infer for this model. null removes an optional field of the plane.",
      "properties": {
        "enabled": {
          "anyOf": [{"$ref": "#/definitions/infer/properties/enabled"}, {"type": "null"}]
        },
        "replicas": {
          "anyOf": [{"$ref": "#/definitions/infer/properties/replicas"}, {"type": "null"}]
        },
        "backend_images": {
          "anyOf": [{"$ref": "#/definitions/infer/properties/backend_images"}, {"type": "null"}]
        },
        "image": {"anyOf": [{"$ref": "#/definitions/infer/properties/image"}, {"type": "null"}]},
        "start": {"anyOf": [{"$ref": "#/definitions/infer/properties/start"}, {"type": "null"}]},
        "env": {"anyOf": [{"$ref": "#/definitions/infer/properties/env"}, {"type": "null"}]},
        "publish": {
          "anyOf": [{"$ref": "#/definitions/infer/properties/publish"}, {"type": "null"}]
        },
        "storage": {
          "anyOf": [{"$ref": "#/definitions/infer/properties/storage"}, {"type": "null"}]
        },
        "node": false,
        "volumes": false
      }
    },
    "member_worker": {
      "type": "object",
      "description": "Changes of worker for this model. null removes an optional field of the plane.",
      "properties": {
        "backend_images": {
          "anyOf": [{"$ref": "#/definitions/worker/properties/backend_images"}, {"type": "null"}]
        },
        "gpu_device": {
          "anyOf": [{"$ref": "#/definitions/worker/properties/gpu_device"}, {"type": "null"}]
        },
        "gpu_devices": {
          "anyOf": [{"$ref": "#/definitions/worker/properties/gpu_devices"}, {"type": "null"}]
        },
        "image": {"anyOf": [{"$ref": "#/definitions/worker/properties/image"}, {"type": "null"}]},
        "start": {"anyOf": [{"$ref": "#/definitions/worker/properties/start"}, {"type": "null"}]},
        "env": {"anyOf": [{"$ref": "#/definitions/worker/properties/env"}, {"type": "null"}]},
        "publish": {
          "anyOf": [{"$ref": "#/definitions/worker/properties/publish"}, {"type": "null"}]
        },
        "storage": {
          "anyOf": [{"$ref": "#/definitions/worker/properties/storage"}, {"type": "null"}]
        },
        "node": false,
        "volumes": false,
        "assignments": false
      }
    },
    "member_placement": {
      "type": "object",
      "description": "Changes of placement for this model. null removes an optional field of the plane.",
      "properties": {
        "execution_node": {"$ref": "#/definitions/placement/properties/execution_node"},
        "worker_nodes": {
          "anyOf": [
            {"$ref": "#/definitions/placement/properties/worker_nodes"},
            {"type": "null"}
          ]
        },
        "services": {
          "anyOf": [{"$ref": "#/definitions/placement/properties/services"}, {"type": "null"}]
        },
        "app_host": {
          "anyOf": [{"$ref": "#/definitions/placement/properties/app_host"}, {"type": "null"}]
        },
        "primary_node": false
      }
    },
    "member_network": {
      "type": "object",
      "description": "Changes of network for this model. null removes an optional field of the plane.",
      "properties": {
        "gateway_port": {
          "anyOf": [{"$ref": "#/definitions/network/properties/gateway_port"}, {"type": "null"}]
        },
        "inference_port": {
          "anyOf": [
            {"$ref": "#/definitions/network/properties/inference_port"},
            {"type": "null"}
          ]
        },
        "rendezvous_port": {
          "anyOf": [
            {"$ref": "#/definitions/network/properties/rendezvous_port"},
            {"type": "null"}
          ]
        },
        "server_name": {
          "anyOf": [{"$ref": "#/definitions/network/properties/server_name"}, {"type": "null"}]
        },
        "listen_host": {
          "anyOf": [{"$ref": "#/definitions/network/properties/listen_host"}, {"type": "null"}]
        }
      }
    },
    "member_worker_resources": {
      "type": "object",
      "description": "Changes of resources.worker for this model. null removes an optional field of the plane.",
      "properties": {
        "placement_mode": {
          "anyOf": [
            {"$ref": "#/definitions/worker_resources/properties/placement_mode"},
            {"type": "null"}
          ]
        },
        "share_mode": {
          "anyOf": [
            {"$ref": "#/definitions/worker_resources/properties/share_mode"},
            {"type": "null"}
          ]
        },
        "gpu_fraction": {
          "anyOf": [
            {"$ref": "#/definitions/worker_resources/properties/gpu_fraction"},
            {"type": "null"}
          ]
        },
        "memory_cap_mb": {
          "anyOf": [
            {"$ref": "#/definitions/worker_resources/properties/memory_cap_mb"},
            {"type": "null"}
          ]
        },
        "priority": {
          "anyOf": [
            {"$ref": "#/definitions/worker_resources/properties/priority"},
            {"type": "null"}
          ]
        },
        "preemptible": {
          "anyOf": [
            {"$ref": "#/definitions/worker_resources/properties/preemptible"},
            {"type": "null"}
          ]
        }
      }
    },
    "model_member": {
      "type": "object",
      "description": "One more model of the plane. It uses the fields of the plane with the changes of this entry.",
      "properties": {
        "name": {
          "type": "string",
          "description": "Name, unique in the plane. The plane name, two hyphens and this name have at most 63 characters.",
          "pattern": "^[a-z0-9][a-z0-9-]{0,23}$",
          "not": {"const": "primary"}
        },
        "model": {"$ref": "#/definitions/model"},
        "runtime": {"$ref": "#/definitions/member_runtime"},
        "infer": {"$ref": "#/definitions/member_infer"},
        "worker": {"$ref": "#/definitions/member_worker"},
        "placement": {"$ref": "#/definitions/member_placement"},
        "network": {"$ref": "#/definitions/member_network"},
        "resources": {
          "type": "object",
          "description": "Resources of the workers.",
          "properties": {"worker": {"$ref": "#/definitions/member_worker_resources"}},
          "required": ["worker"],
          "additionalProperties": false
        }
      },
      "required": ["name", "model"],
      "additionalProperties": false
    }
  }
})SCHEMA"
