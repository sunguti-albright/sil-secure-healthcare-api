
import json
import os
import re
import boto3

from botocore.exceptions import ClientError

dynamodb = boto3.resource("dynamodb")
table = dynamodb.Table(os.environ["TABLE_NAME"])

CLINICIAN_MAP = json.loads(os.environ["CLINICIAN_MAP"])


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


def security_log(event_type, request_id, outcome):
    print(json.dumps({
        "service": "sil-patients-api",
        "event_type": event_type,
        "request_id": request_id,
        "outcome": outcome
    }))


def lambda_handler(event, context):

    request_id = context.aws_request_id

    # 1. Extract authenticated identity
    claims = (
        event.get("requestContext", {})
        .get("authorizer", {})
        .get("claims", {})
    ) or {}

    user_id = claims.get("sub")

    if not user_id or claims.get("token_use") != "access":
        security_log(
            "AUTHENTICATION_FAILURE", request_id, "DENIED"
        )
        return response(401, {
            "message": "Authentication required"
        })

    # 2. Check user permissions
    scopes = claims.get("scope", "").split()
    clinician_id = CLINICIAN_MAP.get(user_id)

    if (
        not clinician_id
        or "sil-api/patients.read" not in scopes
    ):
        security_log(
            "AUTHORIZATION_FAILURE", request_id, "DENIED"
        )
        return response(403, {
            "message": "Access forbidden"
        })

    # 3. Extract and validate patient ID
    path_params = event.get("pathParameters") or {}
    patient_id = path_params.get("patientId", "")

    if not re.fullmatch(r"PAT-[0-9]{3}", patient_id):
        return response(400, {
            "message": "Invalid patient identifier"
        })

    try:
        # 4. Retrieve patient record
        result = table.get_item(
            Key={"patientId": patient_id}
        )

        patient = result.get("Item")

        if not patient:
            security_log(
                "RECORD_NOT_FOUND", request_id, "DENIED"
            )
            return response(404, {
                "message": "Patient not found"
            })

        # 5. Enforce record-level authorization
        if patient.get("assignedClinician") != clinician_id:
            security_log(
                "BOLA_ACCESS_DENIED", request_id, "DENIED"
            )
            return response(403, {
                "message": "Access forbidden"
            })

        # 6. Return approved fields only
        patient_data = {
            "patientId": patient["patientId"],
            "fullName": patient["fullName"],
            "age": int(patient["age"]),
            "gender": patient["gender"],
            "diagnosis": patient["diagnosis"],
            "bloodGroup": patient["bloodGroup"]
        }

        security_log(
            "PATIENT_ACCESS", request_id, "ALLOWED"
        )

        return response(200, {
            "message": "Patient retrieved successfully",
            "patient": patient_data
        })

    except ClientError:
        security_log(
            "DATABASE_ERROR", request_id, "ERROR"
        )
        return response(500, {
            "message": "Internal server error"
        })
