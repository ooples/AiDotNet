using System;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.StyleEmotion;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.TransferLearning.DomainAdaptation;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

/// <summary>Records what has to be proven for every model that has a record in <c>verification/</c>.</summary>
[Trait("Category", "ModelDone")]
public class ModelDoneInventoryTests
{
    /// <summary>The models with a record.</summary>
    public static TheoryData<Type> Models => new()
    {
        typeof(EmotiVoice<>),
        typeof(Pheme<>),
        typeof(Vevo<>),
        typeof(MedicalSAM2<>),
        typeof(DeepCoralClassifier<>),
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void Inventory_IsRecorded(Type model)
    {
        var inventory = new ModelDoneInventory(model, typeof(ModelDoneInventoryTests).Assembly.GetTypes());
        PaperFidelityResultLog.Write(inventory.ToJson($"{GetType().FullName}.{nameof(Inventory_IsRecorded)}").ToString(Formatting.None));
    }
}
