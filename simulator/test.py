import paho.mqtt.publish as publish
import json

publish.single(
    "gpon/ont/ONT_01/command",
    json.dumps({"command": "restore"}),
    hostname="broker.emqx.io"
)