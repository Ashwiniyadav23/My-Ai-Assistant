
import os
import json
import secrets
import tempfile
import math

import ollama
from flask import Blueprint, request, jsonify, current_app, session
from werkzeug.utils import secure_filename

from safety import SafetyCheckError, check_input, check_output
from evaluators.viva_store import save_flowchart_context

flowchart_bp = Blueprint("flowchart", __name__)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_MARKS_LIMIT = 100
CRITERION_WEIGHTS = (0.30, 0.20, 0.15, 0.25, 0.10)
CRITERION_NAMES = (
    "Flowchart logic and algorithm correctness",
    "Conditions and decision branches",
    "Execution flow and sequence",
    "Dry-run and output correctness",
    "Symbols and presentation",
)
STEP_CHECKS = ("Start", "Input", "Condition/Process", "Output", "Stop")
STEP_CHECK_STATUSES = {"Correct", "Incorrect", "Unclear", "Not applicable"}
EVALUATION_BADGES = {
    "Correct Logic",
    "Minor Improvements Needed",
    "Incorrect Logic",
}
FINAL_RESULTS = {"Pass", "Needs Improvement", "Reattempt Required"}
EVALUATION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "total_marks": {"type": "number"},
        "awarded_marks": {"type": "number"},
        "is_correct": {"type": "boolean"},
        "image_readable": {"type": "boolean"},
        "evaluation_badge": {
            "type": "string",
            "enum": sorted(EVALUATION_BADGES),
        },
        "concept_understanding": {"type": "string", "minLength": 1},
        "step_checks": {
            "type": "array",
            "minItems": len(STEP_CHECKS),
            "maxItems": len(STEP_CHECKS),
            "items": {
                "type": "object",
                "properties": {
                    "step": {"type": "string", "enum": list(STEP_CHECKS)},
                    "student_work": {"type": "string", "minLength": 1},
                    "status": {
                        "type": "string",
                        "enum": sorted(STEP_CHECK_STATUSES),
                    },
                    "feedback": {"type": "string", "minLength": 1},
                },
                "required": ["step", "student_work", "status", "feedback"],
                "additionalProperties": False,
            },
        },
        "criteria": {
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": list(CRITERION_NAMES)},
                    "max_marks": {"type": "number"},
                    "awarded_marks": {"type": "number"},
                    "feedback": {"type": "string", "minLength": 1},
                },
                "required": ["name", "max_marks", "awarded_marks", "feedback"],
                "additionalProperties": False,
            },
        },
        "dry_run": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "input": {"type": "string"},
                    "execution_steps": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string"},
                    },
                    "actual_output": {"type": "string"},
                    "expected_output": {"type": "string"},
                    "passed": {"type": "boolean"},
                },
                "required": [
                    "input",
                    "execution_steps",
                    "actual_output",
                    "expected_output",
                    "passed",
                ],
                "additionalProperties": False,
            },
        },
        "student_dry_run": {
            "type": "object",
            "properties": {
                "provided": {"type": "boolean"},
                "correct": {
                    "anyOf": [
                        {"type": "boolean"},
                        {"type": "null"},
                    ],
                },
                "feedback": {"type": "string", "minLength": 1},
            },
            "required": ["provided", "correct", "feedback"],
            "additionalProperties": False,
        },
        "strengths": {"type": "array", "items": {"type": "string"}},
        "mistakes": {"type": "array", "items": {"type": "string"}},
        "suggestions": {"type": "array", "items": {"type": "string"}},
        "final_result": {
            "type": "string",
            "enum": sorted(FINAL_RESULTS),
        },
        "overall_feedback": {"type": "string", "minLength": 1},
    },
    "required": [
        "total_marks",
        "awarded_marks",
        "is_correct",
        "image_readable",
        "evaluation_badge",
        "concept_understanding",
        "step_checks",
        "criteria",
        "dry_run",
        "student_dry_run",
        "strengths",
        "mistakes",
        "suggestions",
        "final_result",
        "overall_feedback",
    ],
    "additionalProperties": False,
}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def create_evaluation_prompt(question, max_marks):
    return f"""
You are an expert programming teacher and flowchart evaluator.

Evaluate the student's uploaded flowchart against the programming
question below.

QUESTION:
{question}

MAXIMUM MARKS:
{max_marks}

You must independently understand the correct solution before
evaluating the student's flowchart.

Use this evaluation order:

1. Translate the programming question into a checklist of required inputs,
   outputs, rules, conditions, and stated constraints.
2. Derive the correct algorithm from that checklist without copying or assuming
   the student's flowchart is correct. Identify the expected result for each
   test input independently.
3. Read the diagram from START and follow only the arrows that are actually
   visible. Track each process, decision, branch, and output in execution order.
4. Compare the drawn algorithm with the question's requirements and your
   independently derived solution. Judge correctness by behavior, not drawing
   style or whether one example happens to work.

The uploaded image is the student's solution being assessed. Reconstruct and
evaluate the algorithm represented by its actual nodes and arrows; do not
replace it with the correct algorithm you derived or assume what the student
intended to draw.

If the question leaves an important rule or input constraint unspecified,
identify the assumption you use. Do not invent requirements or treat an
assumption as a fact.

================================================
PART 1: FLOWCHART LOGIC AND STRUCTURE
================================================

Check:

1. START and END:
   - Is there a proper START symbol?
   - Is there a proper END symbol?
   - Does execution have a valid beginning and ending?

2. INPUT:
   - Are required inputs taken correctly?
   - Are variables initialized when necessary?

3. PROCESS:
   - Are calculations and assignments correct?
   - Are operations performed in the correct sequence?

4. CONDITIONS:
   - Are conditions logically correct?
   - Are comparison operators correct?
   - Are TRUE and FALSE branches connected correctly?
   - Are all possible cases handled?

5. EXECUTION FLOW:
   - Are arrows connected correctly?
   - For each arrow, can you identify its source node, direction, and
     destination node?
   - Are TRUE/FALSE labels attached to the correct decision arrows?
   - Is the execution sequence logical?
   - Are there missing steps or incorrect connections?
   - Are any arrows missing, reversed, dangling, or connected to the wrong
     node, causing a step to be skipped or an unintended path to be taken?
   - Are there dead ends, unreachable steps, or cycles caused by the arrows?
   - Do line crossings represent actual connections only when a junction or
     node makes that connection clear?
   - Are loops correctly structured when required?
   - Can every reachable path be followed unambiguously from START to END?
   - Do branches rejoin or terminate correctly, without skipping required steps?
   - Does every loop update the variables needed to make progress and terminate?

6. OUTPUT:
   - Does the flowchart produce the expected output?
   - Is the output generated at the correct step?
   - Does it produce all required outputs, in the required form, for the
     different valid paths through the algorithm?

7. SYMBOLS:
   - Oval for START and END.
   - Parallelogram for INPUT and OUTPUT.
   - Rectangle for PROCESS.
   - Diamond for DECISION.
   - Arrows for execution direction.

Do not deduct marks for minor drawing imperfections if the
logical meaning is clear.

================================================
PART 2: DRY-RUN EVALUATION
================================================

This is a VERY IMPORTANT part of the evaluation.

Do not simply look at the flowchart and assume it is correct.

Independently execute the student's flowchart step by step.

Create at least THREE meaningful test cases, using concrete values that are
relevant to the question:

1. Normal input.
2. Boundary or edge input.
3. Input that follows a different decision branch.

Add more cases when needed to exercise every distinct decision outcome,
important boundary, or loop behavior. Do not use three nearly identical
examples as a substitute for branch coverage.

For every test case:

- Start with the given input.
- Execute the student's uploaded flowchart exactly as drawn, starting at START;
  do not dry-run your independently derived reference algorithm instead.
- Execute every process step in order.
- Evaluate each condition.
- Follow the correct TRUE or FALSE branch.
- In execution_steps, name the node or action and show the arrow/branch taken
  to the next node (for example, condition -> TRUE arrow -> process node).
- Record variable values after initialization and every assignment or update.
- State each tested condition and its TRUE/FALSE result.
- Continue until END.
- Record the actual output.
- Independently calculate the expected output from the programming question,
  then compare it with the actual output from the diagram.
- Include the path and intermediate values in execution_steps so another
  person can verify the trace.

For loops:
- Check every loop condition.
- Update variables after each iteration.
- Verify that the loop terminates.
- Identify infinite loops or incorrect iterations.
- Include enough iterations to demonstrate the loop behavior and its exit
  condition; do not skip directly to the final result.

IMPORTANT:

If the flowchart contains an error, execute the flowchart
as drawn. Do not silently correct the student's logic.

The actual output must represent what the student's flowchart
would really produce.

The expected output must represent the correct solution.

If the image contains a student-created dry-run table:
- Read the table carefully.
- Check each row.
- Verify variable updates and intermediate values.
- Verify the final output.
- Identify incorrect rows.
- Report whether the student's table matches the execution of the drawn
  flowchart, not merely the correct reference algorithm.

If no dry-run table is visible, generate your own dry run.
Never claim that a student-provided table exists if it does not.

If an arrow, variable, symbol or text is unclear, report
the uncertainty rather than inventing information.
If the uncertainty prevents a reliable trace, do not claim that test case
passed and do not set is_correct to true.
Describe any arrow problem by the affected source, branch label, or destination
when it is readable; do not guess an unclear connection.

================================================
PART 3: MARKING SCHEME
================================================

Distribute marks proportionally using these criteria:

1. Flowchart logic and algorithm correctness: 30%
2. Conditions and decision branches: 20%
3. Execution flow and sequence: 15%
4. Dry-run and output correctness: 25%
5. Symbols and presentation: 10%

Total: 100%.

Scale all marks proportionally to the teacher's maximum marks
of {max_marks}.

Award partial marks for correct understanding.

Do not award full marks if valid test cases produce incorrect
outputs.

Do not award full correctness based on a single successful path when another
reachable branch, boundary case, or loop behavior is incorrect or unverified.
Explain which requirement or execution path caused any mark deduction.

Do not deduct marks twice for the same underlying mistake.

If the image is unreadable, set image_readable to false,
award zero marks and clearly explain the limitation.
Do not fabricate a dry run.

================================================
PART 4: FINAL RESPONSE FORMAT
================================================

Return ONLY valid JSON. Do not include Markdown code fences.

Use exactly this structure:

{{
    "total_marks": {max_marks},
    "awarded_marks": 0,
    "is_correct": false,
    "image_readable": true,
    "evaluation_badge": "Correct Logic | Minor Improvements Needed | Incorrect Logic",
    "concept_understanding": "What the submitted algorithm demonstrates, based only on visible evidence.",
    "step_checks": [
        {{
            "step": "Start",
            "student_work": "Describe only what is visible.",
            "status": "Correct | Incorrect | Unclear | Not applicable",
            "feedback": "Specific observation."
        }},
        {{
            "step": "Input",
            "student_work": "Describe only what is visible.",
            "status": "Correct | Incorrect | Unclear | Not applicable",
            "feedback": "Specific observation."
        }},
        {{
            "step": "Condition/Process",
            "student_work": "Describe only what is visible.",
            "status": "Correct | Incorrect | Unclear | Not applicable",
            "feedback": "Specific observation."
        }},
        {{
            "step": "Output",
            "student_work": "Describe only what is visible.",
            "status": "Correct | Incorrect | Unclear | Not applicable",
            "feedback": "Specific observation."
        }},
        {{
            "step": "Stop",
            "student_work": "Describe only what is visible.",
            "status": "Correct | Incorrect | Unclear | Not applicable",
            "feedback": "Specific observation."
        }}
    ],

    "criteria": [
        {{
            "name": "Flowchart logic and algorithm correctness",
            "max_marks": 0,
            "awarded_marks": 0,
            "feedback": "Explain the logic."
        }},
        {{
            "name": "Conditions and decision branches",
            "max_marks": 0,
            "awarded_marks": 0,
            "feedback": "Explain condition correctness."
        }},
        {{
            "name": "Execution flow and sequence",
            "max_marks": 0,
            "awarded_marks": 0,
            "feedback": "Explain execution flow."
        }},
        {{
            "name": "Dry-run and output correctness",
            "max_marks": 0,
            "awarded_marks": 0,
            "feedback": "Explain dry-run results."
        }},
        {{
            "name": "Symbols and presentation",
            "max_marks": 0,
            "awarded_marks": 0,
            "feedback": "Explain symbol usage."
        }}
    ],

    "dry_run": [
        {{
            "input": "Test input",
            "execution_steps": [
                "Step 1",
                "Step 2"
            ],
            "actual_output": "Output produced by student flowchart",
            "expected_output": "Correct output",
            "passed": false
        }}
    ],

    "student_dry_run": {{
        "provided": false,
        "correct": null,
        "feedback": "Say whether a student table was visible and, if so, explain row-level findings."
    }},

    "strengths": [],
    "mistakes": [],
    "suggestions": [],

    "final_result": "Pass | Needs Improvement | Reattempt Required",
    "overall_feedback": "Simple teacher-style feedback."
}}

STRICT RULES:

- step_checks must contain exactly the five listed rows in the listed order.
- Use only the listed status values. Use Not applicable only when the step is
  genuinely unnecessary for the question; use Incorrect when a required step
  is missing.
- Every step_checks row must include non-empty student_work and feedback.
  Briefly justify correct and not-applicable results too; never leave feedback
  blank.
- evaluation_badge must be exactly Correct Logic, Minor Improvements Needed,
  or Incorrect Logic. Base it on the algorithm and arrows, not neatness alone.
- concept_understanding must describe evidence in the diagram and must not
  claim certainty about the student's thoughts or intentions.
- final_result must be exactly Pass, Needs Improvement, or Reattempt Required.
  Pass requires correct logic and verified relevant paths. Use Needs
  Improvement for a mostly sound solution with specific gaps; use Reattempt
  Required for fundamental logic errors or an unreadable/unverifiable solution.
- dry_run must contain at least three concrete test cases. Each execution_steps
  entry must show the node/action, variable or expression values, condition
  result when applicable, and the actual arrow/branch followed.
- student_dry_run.provided must be true only if a student-created dry-run is
  actually visible. If false, set correct to null and state that your dry runs
  are independently generated.
- Keep each criterion feedback specific. Include arrow sources/destinations,
  incorrect branch connections, or missing steps when visible.
- All five criterion maximum marks must add up to {max_marks}.
- All five awarded marks must add up to awarded_marks.
- awarded_marks must be between 0 and {max_marks}.
- is_correct is true only when the flowchart logic and
  tested execution satisfy the programming question across the relevant paths.
- Do not mark an unclear image as correct.
- A plausible-looking diagram or one passing sample is not sufficient evidence
  of correctness.
- Do not invent student work.
- Explain mistakes in simple English.
- Return valid JSON only.
"""


def _save_viva_context(question, max_marks, evaluation):
    owner_id = session.get("viva_owner_id")

    if not isinstance(owner_id, str) or not owner_id:
        owner_id = secrets.token_urlsafe(32)
        session["viva_owner_id"] = owner_id

    save_flowchart_context(owner_id, question, max_marks, evaluation)


@flowchart_bp.route("/evaluate-flowchart", methods=["POST"])
def evaluate_flowchart():

    image_path = None

    try:
        # 1. Read question
        question = request.form.get("question", "").strip()

        if not question:
            return jsonify({
                "error": "Please provide a programming question."
            }), 400
        check_input("flowchart", question)

        # 2. Validate maximum marks
        try:
            max_marks = float(request.form.get("max_marks", "10"))
        except ValueError:
            return jsonify({
                "error": "Invalid maximum marks."
            }), 400

        if (
            not math.isfinite(max_marks)
            or max_marks <= 0
            or max_marks > MAX_MARKS_LIMIT
        ):
            return jsonify({
                "error": "Maximum marks must be between 0 and 100."
            }), 400

        # 3. Check uploaded image
        if "flowchart" not in request.files:
            return jsonify({
                "error": "Please upload a flowchart image."
            }), 400

        file = request.files["flowchart"]

        if not file.filename:
            return jsonify({
                "error": "No image selected."
            }), 400

        if not allowed_file(file.filename):
            return jsonify({
                "error": "Only PNG, JPG, JPEG and WebP images are allowed."
            }), 400

        extension = secure_filename(file.filename).rsplit(".", 1)[1].lower()

        # 4. Save image temporarily
        with tempfile.NamedTemporaryFile(
            prefix="flowchart-",
            suffix=f".{extension}",
            delete=False
        ) as temp_file:
            image_path = temp_file.name

        file.save(image_path)

        # 5. Create evaluation prompt
        prompt = create_evaluation_prompt(question, max_marks)

        # 6. Evaluate using Gemma 3 Vision
        model = "gemma3"

        response = ollama.chat(
            model=model,
            format=EVALUATION_RESPONSE_SCHEMA,
            options={"num_ctx": 8192, "num_predict": 4096},
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_path]
                }
            ]
        )
        check_output("flowchart", prompt, response["message"]["content"])

        # 7. Parse AI response
        result = json.loads(response["message"]["content"])

        if not isinstance(result, dict):
            raise ValueError("AI response must be a JSON object.")

        # 8. Validate image readability
        if not isinstance(result.get("image_readable"), bool):
            raise ValueError("Invalid image readability value.")

        if not result["image_readable"]:
            result["awarded_marks"] = 0
            result["is_correct"] = False
            _save_viva_context(question, max_marks, result)

            return jsonify({
                "success": True,
                "evaluation": result
            })

        if not isinstance(result.get("is_correct"), bool):
            raise ValueError("Invalid overall correctness value.")
        if result.get("evaluation_badge") not in EVALUATION_BADGES:
            raise ValueError("Invalid evaluation badge.")
        if result.get("final_result") not in FINAL_RESULTS:
            raise ValueError("Invalid final result.")
        if (
            not isinstance(result.get("concept_understanding"), str)
            or not result["concept_understanding"].strip()
        ):
            raise ValueError("Missing concept understanding.")

        step_checks = result.get("step_checks")
        if not isinstance(step_checks, list) or len(step_checks) != len(STEP_CHECKS):
            raise ValueError("Invalid flowchart step checks.")
        checks_by_step = {}
        for check in step_checks:
            if (
                not isinstance(check, dict)
                or check.get("step") not in STEP_CHECKS
                or check.get("status") not in STEP_CHECK_STATUSES
                or not isinstance(check.get("student_work"), str)
                or not check["student_work"].strip()
                or not isinstance(check.get("feedback"), str)
                or not check["feedback"].strip()
            ):
                raise ValueError("Invalid flowchart step check.")
            if check["step"] in checks_by_step:
                raise ValueError("Duplicate flowchart step check.")
            checks_by_step[check["step"]] = check
        if set(checks_by_step) != set(STEP_CHECKS):
            raise ValueError("Incomplete flowchart step checks.")
        result["step_checks"] = [
            checks_by_step[step]
            for step in STEP_CHECKS
        ]

        # 9. Validate and normalize criterion marks
        criteria = result.get("criteria")

        if not isinstance(criteria, list) or len(criteria) != 5:
            return jsonify({
                "error": "AI returned an invalid evaluation criteria format."
            }), 502
        criteria_by_name = {}
        for item in criteria:
            if (
                not isinstance(item, dict)
                or item.get("name") not in CRITERION_NAMES
                or item["name"] in criteria_by_name
            ):
                raise ValueError("Invalid or duplicate evaluation criterion.")
            criteria_by_name[item["name"]] = item
        if set(criteria_by_name) != set(CRITERION_NAMES):
            raise ValueError("Incomplete evaluation criteria.")
        criteria = [criteria_by_name[name] for name in CRITERION_NAMES]
        result["criteria"] = criteria

        expected_maxima = [
            round(max_marks * weight, 2)
            for weight in CRITERION_WEIGHTS
        ]
        expected_maxima[-1] = round(
            max_marks - sum(expected_maxima[:-1]),
            2
        )
        normalized_awarded = 0

        for item, expected_max in zip(criteria, expected_maxima):
            if not isinstance(item, dict):
                raise ValueError("Invalid evaluation criterion.")

            model_max = float(item["max_marks"])
            model_awarded = float(item["awarded_marks"])

            if (
                not math.isfinite(model_max)
                or not math.isfinite(model_awarded)
                or model_max < 0
                or model_awarded < 0
            ):
                raise ValueError("Invalid criterion marks.")

            if model_max == 0:
                if model_awarded > 0:
                    current_app.logger.warning(
                        "Gemma awarded marks against a zero maximum for criterion %s; capping at zero.",
                        item["name"],
                    )
                normalized_item_awarded = 0
            else:
                if model_awarded > model_max:
                    current_app.logger.warning(
                        "Gemma awarded marks above the maximum for criterion %s; capping at its maximum.",
                        item["name"],
                    )
                    model_awarded = model_max
                normalized_item_awarded = min(
                    expected_max,
                    round(expected_max * model_awarded / model_max, 2)
                )

            item["max_marks"] = expected_max
            item["awarded_marks"] = normalized_item_awarded
            normalized_awarded += normalized_item_awarded

        result["total_marks"] = max_marks
        result["awarded_marks"] = round(normalized_awarded, 2)

        # 11. Validate dry-run output
        dry_run = result.get("dry_run")

        if not isinstance(dry_run, list) or len(dry_run) < 3:
            return jsonify({
                "error": "AI did not return at least three valid dry-run cases."
            }), 502

        for test in dry_run:
            if not isinstance(test, dict):
                raise ValueError("Invalid dry-run case.")
            required_fields = [
                "input",
                "execution_steps",
                "actual_output",
                "expected_output",
                "passed"
            ]

            if not all(field in test for field in required_fields):
                raise ValueError("Incomplete dry-run result.")

            if (
                not isinstance(test["input"], str)
                or not isinstance(test["actual_output"], str)
                or not isinstance(test["expected_output"], str)
                or not isinstance(test["execution_steps"], list)
                or not test["execution_steps"]
                or not all(
                    isinstance(step, str) and step.strip()
                    for step in test["execution_steps"]
                )
                or not isinstance(test["passed"], bool)
            ):
                raise ValueError("Invalid dry-run pass value.")

        student_dry_run = result.get("student_dry_run")
        if (
            not isinstance(student_dry_run, dict)
            or not isinstance(student_dry_run.get("provided"), bool)
            or (
                student_dry_run.get("correct") is not None
                and not isinstance(student_dry_run["correct"], bool)
            )
            or (
                student_dry_run["provided"]
                and not isinstance(student_dry_run.get("correct"), bool)
            )
            or not isinstance(student_dry_run.get("feedback"), str)
            or not student_dry_run["feedback"].strip()
        ):
            raise ValueError("Invalid student dry-run evaluation.")
        if not student_dry_run["provided"]:
            student_dry_run["correct"] = None

        # 12. Return complete evaluation
        _save_viva_context(question, max_marks, result)

        return jsonify({
            "success": True,
            "evaluation": result
        })

    except json.JSONDecodeError:
        current_app.logger.warning(
            "Gemma returned invalid JSON (done_reason=%s, eval_count=%s).",
            response.get("done_reason"),
            response.get("eval_count"),
        )
        return jsonify({
            "error": "Gemma returned an incomplete evaluation. Please try again."
        }), 502

    except (ValueError, KeyError, TypeError) as e:
        current_app.logger.exception("Invalid evaluation response")
        return jsonify({
            "error": f"Gemma returned invalid evaluation data: {e}"
        }), 502

    except ollama.ResponseError as e:

        if e.status_code == 404:
            return jsonify({
                "error": "Gemma 3 is not installed. Run 'ollama pull gemma3'."
            }), 503

        current_app.logger.exception("Ollama evaluation error")

        return jsonify({
            "error": "The local AI model could not evaluate the flowchart."
        }), 502

    except SafetyCheckError:
        raise

    except Exception:
        current_app.logger.exception("Flowchart evaluation failed")

        return jsonify({
            "error": "Flowchart evaluation failed. Check server logs."
        }), 500

    finally:
        # 13. Delete temporary image
        if image_path and os.path.exists(image_path):
            os.remove(image_path)
