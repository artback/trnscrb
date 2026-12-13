# trnscrb HTTP server on kramer (Nomad, docker, host network).
#
# Build the image from this repo:
#   docker build -f deploy/Dockerfile.server -t trnscrb-server:<version> .
#
# Run with the server token in the environment (it is not committed):
#   TRNSCRB_SERVER_TOKEN=... nomad job run deploy/trnscrb.nomad
#
# The transcripts live in the docker volume `trnscrb_state`
# (/opt/trnscrb/home/meeting-notes), so redeploys keep the archive.
job "trnscrb" {
  datacenters = ["marseille"]
  type        = "service"

  constraint {
    attribute = "${attr.unique.hostname}"
    value     = "kramer"
  }

  group "trnscrb" {
    task "trnscrb" {
      driver = "docker"

      config {
        image        = "trnscrb-server:0.9.11"
        network_mode = "host"
        # --notes is explicit: swift-corelibs' NSHomeDirectory() ignores $HOME
        # on Linux and would fall back to /root/meeting-notes.
        args = [
          "--host", "0.0.0.0",
          "--port", "8765",
          "--notes", "/opt/trnscrb/home/meeting-notes",
        ]

        mount {
          type   = "volume"
          source = "trnscrb_state"
          target = "/opt/trnscrb"
        }
      }

      env {
        HOME                 = "/opt/trnscrb/home"
        TRNSCRB_SERVER_TOKEN = "set-me"
      }

      resources {
        cpu    = 500
        memory = 1024
      }
    }
  }
}
