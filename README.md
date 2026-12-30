# pvp-model
The neural network powering the PvP Agent.


# Generate protobuf declarations
```
python -m grpc_tools.protoc -Iproto --python_out=. --pyi_out=. --grpc_python_out=. proto/route.proto
```