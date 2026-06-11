from echo_env import CallToolAction, EchoEnv

with EchoEnv(base_url="http://localhost:8000").sync() as client:
    result = client.reset()
    result = client.step(CallToolAction(
                tool_name="echo_message",
                arguments={"message": "hello"},
            ))
    print(result.observation)