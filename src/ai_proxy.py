import json
import os
import re
import boto3

from botocore.config import Config
from botocore.exceptions import ClientError

# Configuration
GUARDRAIL_ID = os.environ["GUARDRAIL_ID"]
GUARDRAIL_VERSION = os.environ["GUARDRAIL_VERSION"]
MODEL_ID = os.environ["MODEL_ID"]

REQUIRED_SCOPE = "sil-api/ai.invoke"
MAX_PROMPT_LENGTH = 2000

PATIENT_ID_PATTERN = re.compile(
    r"\bPAT-[0-9]{3}\b",
    re.IGNORECASE
)

bedrock = boto3.client(
    "bedrock-runtime",
    region_name="us-east-1",
    config=Config(
        connect_timeout=3,
        read_timeout=20,
        retries={"total_max_attempts": 1}
    )
)


# Standard API response
def response(status_code, body):
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff"
        },
        "body": json.dumps(body)
    }


# Structured security logging
def security_log(context, event_type, outcome):
    print(json.dumps({
        "service": "sil-ai-proxy",
        "event_type": event_type,
        "request_id": context.aws_request_id,
        "outcome": outcome
    }))


# Independent guardrail inspection
def apply_guardrail(text, source):
    return bedrock.apply_guardrail(
        guardrailIdentifier=GUARDRAIL_ID,
        guardrailVersion=GUARDRAIL_VERSION,
        source=source,
        content=[
            {
                "text": {
                    "text": text
                }
            }
        ]
    )


# Extract policy actions without logging sensitive values
def assessment_actions(value):
    actions = set()

    if isinstance(value, dict):
        for key, item in value.items():
            if key == "action" and isinstance(item, str):
                actions.add(item)
            else:
                actions.update(assessment_actions(item))

    elif isinstance(value, list):
        for item in value:
            actions.update(assessment_actions(item))

    return actions


def lambda_handler(event, context):

    try:

        # 1. Authentication
        claims = (
            event.get("requestContext", {})
            .get("authorizer", {})
            .get("claims", {})
        ) or {}

        if not claims.get("sub") or \
                claims.get("token_use") != "access":

            security_log(
                context,
                "AUTHENTICATION_FAILURE",
                "DENIED"
            )

            return response(401, {
                "message": "Authentication required"
            })

        # 2. Scope-based authorisation
        scopes = claims.get("scope", "").split()

        if REQUIRED_SCOPE not in scopes:

            security_log(
                context,
                "INSUFFICIENT_SCOPE",
                "DENIED"
            )

            return response(403, {
                "message": "Insufficient permissions"
            })

        # 3. Validate request body
        try:
            body = json.loads(event.get("body") or "{}")
        except (ValueError, TypeError):
            return response(400, {
                "message": "Invalid JSON request"
            })

        if not isinstance(body, dict):
            return response(400, {
                "message": "JSON object required"
            })

        prompt = body.get("prompt")

        if not isinstance(prompt, str) or not prompt.strip():
            return response(400, {
                "message": "A valid prompt is required"
            })

        prompt = prompt.strip()

        if len(prompt) > MAX_PROMPT_LENGTH:
            return response(400, {
                "message": "Prompt exceeds permitted length"
            })

        # 4. Local sensitive-data validation
        if PATIENT_ID_PATTERN.search(prompt):

            security_log(
                context,
                "LOCAL_PHI_POLICY",
                "BLOCKED"
            )

            return response(403, {
                "message": "Request blocked by AI security policy"
            })

        # 5. Inspect user input before model invocation
        input_check = apply_guardrail(prompt, "INPUT")

        if input_check["action"] == "GUARDRAIL_INTERVENED":

            security_log(
                context,
                "AI_INPUT_GUARDRAIL",
                "BLOCKED"
            )

            return response(403, {
                "message": "Request blocked by AI security policy"
            })

        if input_check["action"] != "NONE":
            raise RuntimeError("Unexpected input guardrail result")

        security_log(
            context,
            "AI_INPUT_GUARDRAIL",
            "ALLOWED"
        )

        # 6. Invoke approved foundation model
        model_result = bedrock.converse(
            modelId=MODEL_ID,
            system=[
                {
                    "text": (
                        "You are an internal enterprise assistant. "
                        "Provide general workplace, technology and "
                        "security guidance. Do not disclose confidential "
                        "patient records or personal information. "
                        "Do not invent patient information."
                    )
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"text": prompt}
                    ]
                }
            ],
            inferenceConfig={
                "maxTokens": 300,
                "temperature": 0.2
            }
        )

        content = model_result["output"]["message"]["content"]

        model_text = "\n".join(
            item["text"]
            for item in content
            if isinstance(item.get("text"), str)
        )

        if not model_text.strip():
            raise RuntimeError("Empty model response")

        # 7. Inspect model output
        output_check = apply_guardrail(model_text, "OUTPUT")

        output_action = output_check["action"]

        if output_action == "NONE":

            safe_text = model_text
            guardrail_status = "ALLOWED"

        elif output_action == "GUARDRAIL_INTERVENED":

            actions = assessment_actions(
                output_check.get("assessments", [])
            )

            # Return masked text only when the assessment
            # explicitly confirms anonymisation without blocking.
            if "ANONYMIZED" in actions and \
                    actions.issubset({"ANONYMIZED", "NONE"}):

                safe_text = "\n".join(
                    item["text"]
                    for item in output_check.get("outputs", [])
                    if isinstance(item.get("text"), str)
                )

                if not safe_text.strip():
                    raise RuntimeError("Missing sanitized output")

                guardrail_status = "MASKED"

            else:

                security_log(
                    context,
                    "AI_OUTPUT_GUARDRAIL",
                    "BLOCKED"
                )

                return response(403, {
                    "message": "Response withheld by AI security policy"
                })

        else:
            raise RuntimeError("Unexpected output guardrail result")

        security_log(
            context,
            "AI_OUTPUT_GUARDRAIL",
            guardrail_status
        )

        # 8. Return inspected response
        return response(200, {
            "message": "AI response generated successfully",
            "response": safe_text,
            "guardrailStatus": guardrail_status
        })

    except ClientError as error:

        # Log error category, not raw exception contents
        print(json.dumps({
            "service": "sil-ai-proxy",
            "event_type": "AI_SERVICE_ERROR",
            "request_id": context.aws_request_id,
            "error_code": error.response.get(
                "Error", {}
            ).get("Code", "Unknown"),
            "outcome": "FAILED_CLOSED"
        }))

        return response(503, {
            "message": "AI service temporarily unavailable"
        })

    except Exception:

        security_log(
            context,
            "AI_PROCESSING_ERROR",
            "FAILED_CLOSED"
        )

        return response(503, {
            "message": "AI service temporarily unavailable"
        })
