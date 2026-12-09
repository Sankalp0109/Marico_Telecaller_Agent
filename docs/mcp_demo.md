# Demo script: human-in-the-loop guardrails over MCP

This is a live, reproducible walkthrough proving that a sensitive action on
a real call (`confirm_order`, `escalate_to_human`, `set_do_not_call`) cannot
execute without an explicit human approval delivered through a real MCP
elicitation round-trip -- not a mocked prompt, not a code comment, an actual
protocol-level pause that a connected MCP client has to answer.

Everything below was run against this repo's own server during this build
(`uvicorn backend.main:app --port 8000`) using the official
`@modelcontextprotocol/inspector` tool (`npx -y @modelcontextprotocol/inspector`,
no install step needed) -- the commands and output are real, not illustrative.

## Part 1 -- prove the guardrail from the command line (no browser needed)

Start a call (any retailer) and grab its `session_id`:

```bash
SID=$(curl -s -X POST http://127.0.0.1:8000/api/call/start \
  -H "Content-Type: application/json" \
  -d '{"retailer_id":"R001","voice_gender":"female"}' \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['session_id'])")
echo $SID
```

Add a line item -- a **non-sensitive** tool, executes immediately, no approval needed:

```bash
npx -y @modelcontextprotocol/inspector --cli --server-url http://127.0.0.1:8000/mcp/ --transport http \
  --method tools/call --tool-name add_order_item \
  --tool-arg session_id=$SID sku_id=P007 quantity=2 --format json
```

```json
{"result":{"content":[{"type":"text","text":"{\n  \"accepted\": true,\n  \"draft_order\": [...],\n  \"order_value_inr\": 1640.0\n}"}],"isError":false}}
```

Now try to confirm the order -- `confirm_order` is in `tools.SENSITIVE_TOOLS`. The
CLI has no human attached to answer the elicitation, so it reports the
request as cancelled, and the guardrail **fails closed**: the order is
never written.

```bash
npx -y @modelcontextprotocol/inspector --cli --server-url http://127.0.0.1:8000/mcp/ --transport http \
  --method tools/call --tool-name confirm_order --tool-arg session_id=$SID --format json
```

```json
{"result":{"content":[{"type":"text","text":"{\"error\": \"blocked_by_human_reviewer\", \"tool\": \"confirm_order\", \"reason\": \"human_CancelledElicitation\"}"}],"isError":true}}
```

Check the trace -- the block is on the record, with no inner `tool_call`
span for `confirm_order` (proof `tools.execute_tool` never ran):

```bash
curl -s http://127.0.0.1:8000/api/observability/trace/$SID | python3 -m json.tool
```

## Part 2 -- watch a human actually approve it, in the Inspector's web UI

This is the part worth showing a reviewer live: the same `confirm_order`
call, but this time a real person sees the elicitation dialog and clicks
Accept.

1. Start a new call and note its `session_id` the same way as Part 1 (or
   reuse the browser demo at `http://127.0.0.1:8000/` -- its `session_id`
   is in the browser dev console / network tab after you click Start Call).
2. Launch the Inspector's web UI:
   ```bash
   npx -y @modelcontextprotocol/inspector
   ```
   It prints a URL with an auth token baked in and opens your browser to it, e.g.:
   ```
   MCP Inspector Web is up and running at:
      http://127.0.0.1:6274?MCP_INSPECTOR_API_TOKEN=<token>
   ```
3. In the Inspector UI: set **Transport Type** to `Streamable HTTP`, **URL**
   to `http://127.0.0.1:8000/mcp/`, click **Connect**.
4. Go to the **Tools** tab, select `confirm_order`, enter the `session_id`
   from step 1, click **Run Tool**.
5. An **Elicitation Request** dialog pops up in the Inspector, showing the
   message `mcp_server.py` sends: *"Human approval required to run
   'confirm_order' with arguments {...}. Approve?"*, with an `approve`
   checkbox and a `note` field (the schema is `ApprovalDecision` in
   `mcp_server.py`).
   - Leave `approve` unchecked and submit → same `blocked_by_human_reviewer`
     result as Part 1, this time from an explicit human decline rather than
     a non-interactive client's auto-cancel.
   - Check `approve`, add a note (e.g. "looks correct, approved"), submit →
     the tool actually runs: you get back the real confirmed-order JSON
     (`order_id`, items, `confirmation_status: "CONFIRMED"`), and
     `GET /api/observability/trace/{session_id}` now shows the `tool_call`
     span for `confirm_order` that was missing in the declined case.

## Optional -- Claude Desktop as the human-in-the-loop client

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "marico-telecalling": {
      "url": "http://127.0.0.1:8000/mcp/"
    }
  }
}
```

Restart Claude Desktop, and `confirm_order`/`escalate_to_human`/
`set_do_not_call` will surface the same elicitation as a native approval
dialog inside the Claude Desktop app itself -- the point being that the
guardrail lives in the server (`mcp_server.py`'s `GuardrailMiddleware`), not
in whichever client happens to be driving it.
