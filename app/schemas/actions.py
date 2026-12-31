from pydantic import BaseModel, Field, StrictBool, field_validator


class ResumeRequest(BaseModel):
    conversation_id: int
    control_version: int = Field(ge=0)
    order_id: str | None = Field(default=None, min_length=1)   # 订单选择器点选
    order_item_id: int | None = Field(default=None, gt=0, strict=True)
    refund_description: str | None = Field(default=None, min_length=4, max_length=1000)
    confirmed: StrictBool | None = None
    cancel: StrictBool = False
    refund_case_id: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("refund_description")
    @classmethod
    def validate_refund_description(cls, value):
        if value is None:
            return None
        value = value.strip()
        if len(value) < 4:
            raise ValueError("退款问题描述至少需要四个字符")
        return value
