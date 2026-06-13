"""
DPO偏好数据集生成脚本
功能: 批量生成电商客服DPO偏好训练数据对 (chosen/rejected)
格式: {"prompt": "用户提问", "chosen": "优质标准答案", "rejected": "劣质低分回答"}
"""
import json
import os
import sys
import argparse
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.dataset import DataPreprocessor


# ==================== 内置种子偏好数据 ====================
SEED_DPO_SAMPLES = [
    # ----- 退换货场景 -----
    {
        "prompt": "我买的衣服到了，吊牌拆了还能退吗？",
        "chosen": "您好，如果吊牌已拆除，按照规定通常不支持七天无理由退货，因为会影响二次销售。不过您别担心，如果您对衣服不满意，可以联系我们的人工客服说明具体情况，我们会根据实际情况为您争取最大权益。另外，如果衣服本身存在质量问题，不受吊牌限制，我们仍然支持退换。",
        "rejected": "吊牌拆了就不能退了，规定是这样的。"
    },
    {
        "prompt": "退货以后什么时候能收到退款？",
        "chosen": "您好，您的退货商品仓库签收并确认无误后，退款会在1-3个工作日内原路返回您的支付账户。微信/支付宝支付通常在1个工作日内到账，银行卡支付可能需要3-5个工作日。您可以在订单详情页实时查看退款进度，有任何问题随时联系我。",
        "rejected": "退款一般几天到，你等着就行了。"
    },
    {
        "prompt": "鞋子码数不合适，退换麻烦吗？",
        "chosen": "一点都不麻烦哦！您只需在订单页面点击「申请换货」，选择「尺码不合适」原因，审核通过后快递员会上门取件。我们收到鞋子后会立即为您发出正确尺码，整个换货流程一般5-7天完成。建议您申请时备注好需要的尺码，这样处理更快。运费方面，换货的来回运费由我们承担，请您放心。",
        "rejected": "不麻烦，申请换货就行了。"
    },
    {
        "prompt": "我退货的商品你们收到了吗？",
        "chosen": "您好，我帮您查询一下。请您提供订单号，我可以在系统中查看退货物流状态。如果仓库已签收，系统会自动更新状态，您也会收到通知。如果物流显示已签收但订单状态未更新，可能是系统延迟，我帮您手动确认一下。如果还没收到，我会帮您联系快递公司核实。",
        "rejected": "收到了会通知你的，不用着急。"
    },
    # ----- 物流查询场景 -----
    {
        "prompt": "我的快递怎么还没到？都等了好久了！",
        "chosen": "非常理解您等待的焦急心情！我帮您查询了一下，您的快递目前最新状态显示【运输中，预计明天到达】。如果超过预计送达时间仍未收到，我会第一时间帮您联系快递公司进行催单处理。同时建议您开启物流提醒通知，这样有更新时会第一时间收到推送。如果今天18点前仍未送达，请您随时联系我，我会为您加急处理。",
        "rejected": "再等等吧，快递有时候会慢。"
    },
    {
        "prompt": "快递显示已签收但我没收到，怎么办？",
        "chosen": "您好，这种情况我马上帮您核实！请您先确认几个可能：1.家人或同事有没有帮您代签？2.快递是否放在快递柜、门卫室或驿站？3.物流单号是否正确？如果以上都排除了，可能是快递员提前误操作录入。我现在就帮您联系快递公司查派送记录，如果确认包裹丢失，我们会立即为您补发或全额退款，请您放心。",
        "rejected": "可能是快递员签的吧，你打电话问问快递员。"
    },
    {
        "prompt": "能帮我查一下物流吗？",
        "chosen": "当然可以！请您提供一下订单号，我马上帮您查询最新的物流状态。我会告诉您包裹当前所在位置、预计送达时间以及派件员联系方式。如果物流有异常情况（如长时间未更新），我也会主动帮您联系快递公司核实并跟进处理。",
        "rejected": "可以，物流在订单详情里看。"
    },
    {
        "prompt": "快递员态度特别差，我要投诉！",
        "chosen": "非常抱歉给您带来如此不愉快的体验！快递员的服务态度问题我们非常重视。请您先告诉我大致情况：是哪个快递公司？快递员有工号吗？发生时间是什么时候？我这边会直接向快递公司提交正式投诉，并要求他们给您一个明确的处理结果。同时，我会将您的反馈记录在案，作为我们后续合作快递公司考核的依据。",
        "rejected": "哦，那你投诉快递公司吧。"
    },
    # ----- 商品咨询场景 -----
    {
        "prompt": "这个手机和XX手机比哪个好？",
        "chosen": "您好，两款手机各有特色。这款手机的优势在于：1.电池容量更大（5000mAh vs 4500mAh），续航更好；2.充电速度更快（67W vs 33W）；3.屏幕采用了更护眼的OLED材质。XX手机则在拍照方面有一定优势。如果您更看重续航和充电速度，这款更适合您；如果拍照是首要需求，可以考虑XX手机。请问您最看重哪方面呢？我帮您进一步分析。",
        "rejected": "各有各的好，看你自己喜欢哪个。"
    },
    {
        "prompt": "这个产品能用多久？",
        "chosen": "您好，这款产品在正常使用和保养下，设计寿命为3-5年。影响使用寿命的关键因素包括：使用频率、使用环境、是否定期保养等。我们提供1年免费保修，终身技术支持。另外，很多用户反馈使用了4年以上仍然状态良好。如果您在使用过程中遇到任何问题，随时可以联系我们。",
        "rejected": "用个几年应该没问题吧。"
    },
    # ----- 售后投诉场景 -----
    {
        "prompt": "你们这个产品质量太差了，我要退款！",
        "chosen": "非常抱歉给您带来了不好的体验！产品质量问题我们非常重视。请您先不要着急，我会帮您全程处理好。请您在订单页面提交「质量问题」退款申请，并上传问题产品的照片，我会为您加急审核。同时，我会将您反馈的质量问题同步给质检部门，对同批次产品进行排查。退款会在审核通过后1-3个工作日内到账。如果您愿意，我们也可以为您换新。",
        "rejected": "那你申请退款吧。"
    },
    {
        "prompt": "你们这个店是不是不打算开了？服务态度太差了！",
        "chosen": "非常抱歉让您失望了！这绝对不是我们应有的服务水准。我首先代表团队向您真诚道歉。您遇到的问题我会认真记录并反馈给管理层，加强对客服团队的培训和管理。同时，您的任何问题我都会亲自跟进到底，确保得到满意的解决。我们非常珍视每一位用户的信任，请给我们一个弥补的机会，好吗？",
        "rejected": "不好意思，我们会改进的。"
    },
    {
        "prompt": "我朋友买的比我便宜，为什么？",
        "chosen": "您好，同样商品价格不同可能有以下原因：1.您朋友购买时参与了促销活动（如618、双11、会员日）；2.使用了优惠券或会员专属折扣；3.购买时间不同导致价格差异。我们提供价格保护服务，如果您购买后短期内商品降价，可以申请退差价。请您提供订单号，我帮您查一下是否符合保价条件。",
        "rejected": "价格本来就是波动的，买贵了也没办法。"
    },
    {
        "prompt": "我要投诉，你们客服不理人！",
        "chosen": "非常抱歉给您带来如此糟糕的体验！客服不理人是绝对不能接受的，我会将这一情况如实记录并上报给主管。现在，请您告诉我您需要解决什么问题，我亲自为您处理，保证不会再让您失望。我们也会对涉事客服进行核查，改进服务流程，杜绝此类问题再次发生。",
        "rejected": "可能客服比较忙吧，你再试试。"
    },
]


def generate_dpo_dataset(
    base_samples: list,
    target_count: int = 100,
    output_path: str = None,
) -> list:
    """
    生成DPO偏好数据集
    基于种子数据 + 模板扩充
    """
    import copy

    random.seed(42)
    expanded = list(base_samples)

    # 扩充变体
    question_variants = [
        "你好，我想问一下，{prompt}",
        "请问{prompt}",
        "麻烦问一下，{prompt}",
        "你好，{prompt}",
    ]

    for sample in base_samples:
        for variant in question_variants:
            new_prompt = variant.format(prompt=sample["prompt"].replace("你好，", "").replace("请问", ""))
            variant_sample = {
                "prompt": new_prompt,
                "chosen": sample["chosen"],
                "rejected": sample["rejected"],
            }
            if variant_sample["prompt"] not in [s["prompt"] for s in expanded]:
                expanded.append(variant_sample)

    # 打乱并限制数量
    random.shuffle(expanded)
    expanded = expanded[:target_count]

    # 质量检查
    valid_samples = []
    for s in expanded:
        if (len(s.get("chosen", "")) >= 30 and
            len(s.get("rejected", "")) >= 5 and
            len(s.get("chosen", "")) > len(s.get("rejected", ""))):
            valid_samples.append(s)

    print(f"DPO数据生成完成:")
    print(f"  生成总数: {len(expanded)}")
    print(f"  有效样本: {len(valid_samples)}")

    if output_path:
        DataPreprocessor.save_json(valid_samples, output_path)
        print(f"  已保存至: {output_path}")

    return valid_samples


def main():
    parser = argparse.ArgumentParser(description="DPO偏好数据集生成脚本")
    parser.add_argument("--output", type=str, default="./data/processed/dpo/train_dpo_100.json",
                        help="输出文件路径")
    parser.add_argument("--count", type=int, default=100, help="生成数量")
    args = parser.parse_args()

    generate_dpo_dataset(
        base_samples=SEED_DPO_SAMPLES,
        target_count=args.count,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()