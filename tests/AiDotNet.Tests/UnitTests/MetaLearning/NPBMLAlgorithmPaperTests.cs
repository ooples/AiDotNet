using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// NPBML (Raymond, Chen, Xue and Zhang 2024) against a float64 PyTorch transcription of the authors' code
/// (Decadz/Neural-Procedural-Bias-Meta-Learning: adaconvnet.py, adalossnet.py, meta_learning_npbml.py), with each 3x3
/// convolution a linear map over embeddings. Fixed weights, two inner steps (SGD, Nesterov momentum 0.9, weight decay
/// 5e-4, learning rate 0.01, second order) and the outer gradient; then the outer Adam step.
/// </summary>
/// <remarks>
/// <para>
/// The authors' code departs from the paper in three places, and this implementation follows the paper:
/// (1) its transductive term evaluates the inductive network, where the paper has a transductive network of its own;
/// (2) its "L1" regularizer statistic is the L2 norm, where the paper says L1; (3) it copies the output row into the
/// classifier through <c>.data</c>, so the meta-learned output row the paper describes never receives a gradient.
/// </para>
/// <para>
/// The transcription (reproduced below) runs both ways. <c>official=False</c> is the paper; it must match this
/// implementation everywhere. <c>official=True</c> is the authors' code verbatim, and is run on weights where its two
/// loss-network quirks change no value: the transductive network a copy of the inductive one and the regularizer's
/// weights on the L1 columns zero. There it must match this implementation's loss and logits, and its gradients after
/// the quirks are accounted for: the inductive network's gradient is ours for both networks summed, the transductive
/// network and the output row get none, and the L1 columns of the regularizer's first block are left out.
/// </para>
/// </remarks>
public class NPBMLAlgorithmPaperTests
{
    private const int Width = 4, Ways = 3, Hidden = 5, SupportRows = 6, QueryRows = 6, Total = 996;
    private static readonly int[] SupportLabels = { 0, 0, 1, 1, 2, 2 };
    private static readonly int[] QueryLabels = { 0, 1, 2, 0, 1, 2 };

    private const double PaperLoss = 1.0635014408855032;

    private static readonly double[] PaperLogits =
    {
        -0.46286253613224615, -0.856058837898788, -0.7217437888779241, 0.08118229742300168, 0.2014036576947961,
        0.16484722580221026, 0.21817977579779566, 0.4536742208402641, 0.41421238753128453, -0.13995604113848986,
        -0.22933670866934344, -0.1938253298611577, -0.3709700931003452, -0.7002166528293969, -0.5295643098492059,
        -0.02314783943370699, -0.022337275895008085, 0.03387352667410079
    };

    private static readonly double[] PaperGradient =
    {
        0.03675999151757005, 0.15923022083115326, -0.13701583879970614, 0.022660919131625473, -0.6094619432096762,
        0.5498247718136375, 0.12997282648884922, -0.007843807588760823, -0.0737594882365521, 0.17823169461852092,
        -0.0766713965127397, -0.01168554678245914, 0.00010219772448306682, 0.00010201336496580628,
        9.889354351332825e-05, 9.326051332348158e-05, 0.04014107393448254, 0.04015019705199685, 0.03994808880599153,
        0.030549512056785078, -0.005282882454475824, -0.0052968157917218095, -0.0052816549677926275,
        -0.004049102704585101, -0.03011659950031295, -0.030039208627193635, -0.02978780624090475,
        -0.022709436307413892, 5.161693477629659e-06, 5.255390677793995e-06, 5.247137760994851e-06,
        5.138051720804808e-06, 0.028352479901724667, 0.02834812168552717, 0.028179222076582827, 0.021535976150795735,
        0.0035595434375911544, 0.0035413188084051812, 0.003503682201562593, 0.002663164104472774,
        -0.008068476701925209, -0.008105042473416844, -0.008097231142972356, -0.0062096875592028925,
        4.982772359137736e-06, 5.164285019097187e-06, 5.256178285601806e-06, 5.246014836120995e-06,
        0.03370394836190033, -0.004576177975459263, -0.025264474865881615, 8.479715115507791e-05,
        0.023949114934878307, 0.0030733517464421886, -0.006743906132369012, 0.00012293571455489595,
        0.10694713790819696, -0.07651876978559984, -0.10684951068602606, 0.0, -0.026376480773357105,
        -0.01173504494109356, 0.01804526851261709, 0.0, -0.0026730608615349975, 0.00126187094664948,
        0.0027538451896618917, 0.0, 0.061423152880952, 0.03646211859616057, -0.033984602442873484, 0.0,
        0.0007993775093564964, 0.0024506247514146807, 0.0011525901520504957, 0.0, -0.010379238677434552,
        -0.0356189796708488, -0.014726269880369583, 0.0, -0.00193557454407573, -0.006077503561954344,
        -0.0027471935238657288, 0.0, -0.015257533863688895, -0.053445372685263996, -0.021609887869450273, 0.0,
        -9.691685580086323e-05, -0.0005139434899273473, -0.00023285554985309098, 0.0, -0.0005782812953702707,
        -0.002201945381508477, -0.0008587504787355465, 0.0, -0.0006668990054449069, -0.0025427931277516736,
        -0.0010062448888257707, 0.0, -0.0005583853000847288, -0.002183428951215103, -0.0008960890140995413, 0.0,
        0.0016604117780590537, -0.020085634499648185, -0.003926007485226825, -0.02914589381782611,
        -0.00021846813851686105, -0.001085766816844668, -0.001265806753349683, -0.0010922534470804233,
        -0.015815112042795065, 0.008000234679365503, 0.0017361812420501055, -0.01143738891054058,
        0.004255491937274402, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0036874553431926623, -0.0001894773051401392, -0.014080576273074578, -0.0007490014983864993,
        -2.5361556084048014e-05, -0.00047752813394142627, -0.007953071241771364, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.003940440847734842, 0.0008179401030379695, -0.012194715327984124, -0.0006655888653543803,
        -0.00018323233062794082, -0.000562605508321556, -0.008069547511068332, 0.0, 0.0, -0.0012518911884119735, 0.0,
        -0.001411426704303877, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        -0.00023748566711080476, -0.00021927045983864, -0.002218606870182554, 0.0004908147683837231,
        0.0004908147683837231, 0.0004908147683837231, -0.00038846898024307583, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        -0.0004831095965271143, -0.000526096345498289, -0.0006877772696161364, 0.000979050335876118,
        0.000979050335876118, 0.000979050335876118, 0.0029860221720420525, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2417397014932767e-05, 7.213308451232714e-05, -0.003181056235616702,
        -6.88163071223189e-07, -6.88163071223189e-07, -6.88163071223189e-07, -0.003216062582033416, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 3.909448564127887e-05, 0.00010105310966560212, -0.0033424619618444987,
        -4.9191506774091675e-05, -4.9191506774091675e-05, -4.9191506774091675e-05, -0.003563535811919272, 0.0, 0.0,
        0.0014724443051511694, 0.0, 0.0029371510076283535, 0.0, 0.0, -2.0644892136695737e-06, 0.0,
        -0.00014757452032227505, 0.0, 0.0, -0.00038161620373892367, 0.0, 0.0008781239190046998, 0.0, 0.0,
        0.00033529852986074825, 0.0, 0.002737935013191445, 0.0, 0.0, -0.0009567260414195787, 0.0,
        -0.002459470107895437, 0.0, 0.0, -0.0005258970184865315, 0.0, 0.0011192570383944762, 0.0, 0.0,
        0.0006115403926456853, 0.0, 0.004339541464350961, -0.00042628639482104386, 4.535195675463938e-05,
        -0.0003572835728487551, -0.00032865893795432837, 0.00023306387958504774, 0.0, 0.0, -5.256134307505197e-05,
        0.0, 0.0003883905696498536, 0.0, 0.0, 3.4928436460109335e-07, 0.0, 5.1735905942444765e-05, 0.0, 0.0,
        0.00046627023825109216, 0.0, 0.0002995480046296316, 0.0, 0.0, 0.00024193103085509574, 0.0,
        -0.00021222381983471053, 0.0, 0.0, 0.0003049696391251114, 0.0, 0.0003267624876371366, 0.0, 0.0,
        -0.0007292300839412892, 0.0, 0.0010981658383500494, 0.0, 0.0, -0.0001199909033331079, 0.0,
        0.0002981091328992548, 0.0, 0.0, -0.000456247741924851, 0.0, 0.0008981948905908254, 0.0, 0.0,
        -0.0007691703284335983, 0.0, 0.0018835957532535182, 0.0, 0.0, -0.0002821880997018303, 0.0,
        0.000822477771631893, 0.00021423011544584704, 4.3677948817903385e-05, 0.00139067192321998,
        0.0003910531091854796, 0.0010109633800499532, -0.0007544819291031539, -1.9818578182993256e-05,
        -0.00028737650987592, -0.00015839988422084573, 5.731887668426592e-05, 0.001146959902152309,
        -7.653990988540848e-05, 0.004152849963498076, 0.0019264241164547251, 0.0038649255767824473,
        -0.0010071226358054216, 0.00023132392702959742, 6.176929097323052e-06, -6.430427486406448e-05,
        0.00031246114912819166, 5.332776365914357e-05, 0.001386810666419245, -6.454363611524262e-05,
        0.0038368631266518767, 0.0024078736289574005, 0.0035628884308818165, 0.0011400797443402977,
        0.0014829645614376158, -0.0005101736467519276, -0.0008171605596360774, 0.00018482556101358287,
        0.0002748854841859555, 0.00017178641970188528, 0.00021094562496879114, 0.003043364756058388,
        -0.00048588013237772863, -0.0008534252449266365, 0.00030796138780676396, 9.027984692239443e-05,
        -6.634704412497724e-05, 1.3734763415426297e-05, 0.002811496456643931, 0.0004369267663555669,
        5.891865783207314e-05, -0.0005328698938197211, -4.15135133186086e-05, -7.234895778046089e-05,
        -9.700353714040323e-05, 0.00012298358995322945, -0.001445187057645121, -0.0008669283027443326,
        0.0012370420561859372, 0.00022032396487831448, -2.63187704069404e-05, 3.592103752439151e-05,
        0.0013174208181782766, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.000657617528856632, 3.766756621284349e-05,
        -0.00021086600823947273, 0.0002299262319957656, 0.0, 0.0003420294484384717, 0.00046066510597288414,
        3.5516461577051784e-05, -0.00038109871742998675, -0.0003757788618449847, -0.0003511245288076386,
        -0.002112857840838064, -0.00030902492552379755, -0.0004279609371846009, 1.0616057075636719e-05,
        0.0002716016598942098, 0.0002678103020617094, 0.00025023963737491985, 0.0018012066992227791,
        -6.642387189935446e-05, -0.00010136140356407797, 3.7017975623772174e-05, -8.357379779145501e-07,
        -8.240716952794641e-07, -7.70005487504181e-07, 0.00029894046168423417, 5.234083809724036e-05,
        7.297988285632095e-05, -3.82276851984013e-06, -4.253194639727819e-05, -4.193823195470956e-05,
        -3.918672237662317e-05, -0.000299778451065141, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0006629534664779448,
        -0.0010087911952676102, 0.00035432016420809697, 1.8010105318321615e-05, 1.7758697599055936e-05,
        1.6593573933592135e-05, 0.003025399586403062, -0.0006115452482683836, -0.0009304856196991464,
        0.00032654420907494357, 1.7127328222777157e-05, 1.6888243417358354e-05, 1.5780229050655953e-05,
        0.002791560350212748, -0.00024394429840729226, -0.0003712836926014524, 0.00013064632952993068,
        6.177045494365359e-06, 6.090818518337688e-06, 5.691208312793243e-06, 0.0011125766686545587,
        -0.00013459791474652123, -0.0002045695565443778, 7.106000814368446e-05, 5.1475142163747555e-06,
        5.075658733791323e-06, 4.742651762104803e-06, 0.0006164533041194651, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        -0.00110800210808261, 0.000789651599330839, -2.4298151606981952e-06, -0.0001236569007286109, 0.0,
        5.2362376850969685e-05, 4.979580069079147e-05, 1.795907232549629e-05, 1.4965824712270883e-05, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -6.112772142928813e-05, 0.0004280219580898628,
        -0.0002342916025563511, -0.0002707598595897908, 0.0, -0.00020457566767832395, 0.0009729202896085763,
        -0.00042512404440453694, -0.0003969279013358425, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        -2.69343352623803e-06, 5.248636780124734e-05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        -3.3119799003422763e-05, 1.1093568545127576e-05, -2.253837969109136e-05, -2.614191530251018e-05, 0.0,
        -7.296751544988747e-05, 0.00029830849116849135, -9.148928205742161e-05, -4.7095858359618256e-05, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0001923708368696647,
        0.0006452668165878564, -0.00021963422012885874, -0.00012957720930357834, 0.0, -0.0002455402677029265,
        0.0007992424709464014, -0.0002766159925001559, -0.0001663249710780001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, -6.887118846173225e-05, 5.6662544657221255e-05, 0.0, 0.0, 0.0, 4.194857178854338e-05,
        3.499912205125206e-05, 0.0, 0.0, 0.0, 7.350826820145834e-05, -0.0002479642678858634, 0.0,
        -0.00014092516514215312, 0.0, 0.0, 1.860519072403816e-05, 5.420098398804193e-05, 0.0, 0.0, 0.0,
        -9.436385700154563e-05, -0.00035664607600599925, 0.0, 1.620414332363504e-05, -1.289309876416106e-05,
        -2.014835750260611e-07, -9.59551427399199e-06, -0.0008107860536207886, -5.0757569288734e-05,
        -5.562511197059883e-07, -9.180047176770435e-06, 8.313586105093008e-05, 2.2514259940749784e-05,
        -2.670044859249329e-06, -8.926946597052979e-06, 0.00017039981980522122, -1.6487320036417116e-05,
        1.1095578053012398e-05, -1.8195718388927334e-06, -0.00010542797272044448, -9.686073277222685e-05,
        1.0418855412981759e-05, -3.0458608090918394e-09, -3.867433435062983e-05, -2.230270181502941e-05,
        -9.229576455055261e-07, -4.374862850224504e-05, -0.0012343945508704393, -0.0001819201466083881,
        -2.5385206844281137e-06, -4.18688946675631e-05, -0.000871802514168683, -0.00016619217564526256,
        -1.2135561922046467e-05, -4.0582924693296806e-05, -7.335810906846277e-05, -0.00010516917508346689,
        5.039742803914845e-05, -8.327781820963377e-06, -0.0005793668557744186, -0.00022948762497953243,
        4.747464432005135e-05, -2.0219067266073145e-08, -0.00014922174215241494, -8.612960553917737e-05,
        -7.615422981804709e-07, -3.6049361950074736e-05, -0.0005405493001931007, -0.00014039539229762627,
        -2.092334940877342e-06, -3.4503831602259004e-05, -0.0009601578536484311, -0.00018891746688128475,
        -9.990968642773492e-06, -3.341329342060643e-05, -0.00022478385451618879, -9.252349699954241e-05,
        4.148350135950217e-05, -6.869636175459138e-06, -0.0004962343906765785, -0.0001475973610610037,
        3.9113130963886244e-05, -1.814213461151898e-08, -0.00011775889931693061, -6.798714892214846e-05, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.253974735767971e-05,
        -0.00019365742009343505, -0.00015950730683174185, 0.0, 0.0, 6.491239651228402e-07, 3.072923859063945e-05,
        0.00040810605585466246, 0.00011856438658124131, 1.7835334010207331e-06, 2.9411692911458676e-05,
        0.0008454656208388538, 0.00016683627511514655, 8.516782192282873e-06, 2.8483032357785767e-05,
        0.00020997826265903427, 7.946947105733057e-05, -3.536276581200984e-05, 5.855597077027739e-06,
        0.000425309479205782, 0.0001215991518650112, -3.334105765677816e-05, 1.541978299678402e-08,
        9.976726392929518e-05, 5.7601733382658665e-05, -3.1905719354757166e-08, -1.5563850516932532e-06,
        -0.0004665071198790894, -1.488617486664641e-05, -8.979189245828354e-08, -1.4864073874729608e-06,
        0.00018328443186784742, 4.0155091382093825e-05, -4.398516944431626e-07, -1.4689333968447937e-06,
        0.0001430465478297041, 1.4710668730213535e-06, 1.8337030196864215e-06, -2.894452362291745e-07,
        -3.973736020022882e-06, -4.5065611867986646e-05, 1.6949003552566497e-06, 6.369347893919016e-10,
        -9.909829216371641e-06, -5.704191100668971e-06, -8.145938262179514e-07, -3.859728766316687e-05,
        -0.000806526938117317, -0.00015473179710400646, -2.2397878312950806e-06, -3.6939936516404214e-05,
        -0.000913094468525368, -0.00017755151552406787, -1.0703878629963694e-05, -3.579585674770843e-05,
        -0.00016257624939364917, -9.615745735492231e-05, 4.4449453177107976e-05, -7.3494961347008785e-06,
        -0.0005227894632358403, -0.00017865878309132767, 4.188256126906622e-05, -1.829546085845349e-08,
        -0.0001284853738100181, -7.417091403464623e-05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.2239057368238958e-07, -5.813910788073927e-06, -0.00039304279092179715,
        -2.8846927181468685e-05, -3.372056614866121e-07, -5.56322216322718e-06, 8.012603353016912e-07,
        2.979781260120245e-06, -1.615050490701628e-06, -5.4003762086965526e-06, 6.955567847812197e-05,
        -1.124020915438208e-05, 6.7091059975968265e-06, -1.1047663443059122e-06, -6.757304814483785e-05,
        -4.981913045732176e-05, 6.310771329565534e-06, -2.300803567302108e-09, -2.2394128394037883e-05,
        -1.2917456396668818e-05, -1.1976628755628656e-07, -5.69420421395837e-06, -0.0004615966150795605,
        -2.9810115869001135e-05, -3.3020459789825746e-07, -5.448328611711192e-06, 3.980121928808644e-05,
        1.1302274918633705e-05, -1.5827088652880712e-06, -5.2920099148958895e-06, 9.464544094165466e-05,
        -1.0088233886522917e-05, 6.575546105937128e-06, -1.0812538144336297e-06, -6.305241882863893e-05,
        -5.5298455599855285e-05, 6.1815036467703865e-06, -2.101172578863966e-09, -2.2787176476597628e-05,
        -1.314171353995142e-05, -1.0093219625849338e-07, -4.803813812203059e-06, -0.00046767550283391553,
        -2.6738645219239528e-05, -2.7851189104416737e-07, -4.596029341865016e-06, 7.341426992618888e-05,
        1.809505868827857e-05, -1.3361550197806995e-06, -4.467394905054832e-06, 0.00010692538697556891,
        -7.570863488167405e-06, 5.55201689612007e-06, -9.113986531686959e-07, -4.999794041625171e-05,
        -5.32933941937305e-05, 5.215598444129358e-06, -1.61715773892274e-09, -2.0096087122527107e-05,
        -1.1587301406166721e-05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.00013596948339309503, -6.952275947591699e-06, -0.0001708333596263478, 0.0, 0.0,
        -2.5753702422868882e-05, -2.5230491112245564e-05, -2.129245119116413e-05, 0.0, 0.0, -0.00022778765638612218,
        6.204505102895398e-05, 0.00012252775954075076, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.00010802691509714605,
        0.0001074601936195303, 8.371009733622949e-05, 0.0, 0.0, 0.0007831181124631061, -0.0007967284547828484,
        -0.0006118706932832263, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -7.525073706723201e-06, 0.0,
        1.662158531097929e-05, -0.00012246316495043386, 0.0, -0.00011106059830964624, -3.177780113096981e-05,
        3.948902911778471e-05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0003677410960401692, -0.00012318494180063399,
        0.00012491568767177122, 0.0, 0.0, 0.0009462714833418369, -0.0004240193249076138, -0.0005635295611235451, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.00011191728151164893, 9.79583742528221e-06, 5.343164460986396e-05, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.00044268570755828205, -0.000213998610669386, -0.00026867124509742966, 0.0, 0.0,
        0.0006480674130318146, -0.0002895211332271197, -0.00038554775174933485, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        -1.9378622321766507e-05, 0.0, -6.864210325592242e-05, -1.1688148122128777e-05, 0.0, -8.981555598164787e-06,
        0.0, -9.216187841427479e-06, -7.425697751438707e-06, 0.0, -0.0003639300459630945, 0.0,
        0.00011945256299893716, 0.00020718813303637182, 0.0, 3.9796770168384115e-05, 0.0004354141829321185, 0.0,
        -1.6551730607955968e-05, -7.614642815542125e-05, 0.0, -0.00026179316872377824, 0.0, 3.1865493572209966e-05,
        7.496987708636452e-05, 0.0, 1.8490143615776946e-05, -4.029951770646477e-07
    };

    private const double OfficialLoss = 1.0602895454956;

    private static readonly double[] OfficialLogits =
    {
        -0.445616352419929, -0.8470380350347683, -0.7205986407735867, 0.08093110932248349, 0.20171024855779596,
        0.1653006318940457, 0.20867764346473888, 0.44189337719993294, 0.40801731595344376, -0.13028838121948805,
        -0.22008909816584116, -0.18791748646590162, -0.3415060673064596, -0.6611583992576955, -0.5035637444681231,
        -0.01748388980391974, -0.014769329538882353, 0.03960593505038784
    };

    // Per meta-learned tensor, in parameter order: A, F_a, f_a, W, F_w, f_w, output row, output bias, then the
    // inductive, transductive and regularization networks' (weight, bias, FiLM weight, FiLM bias) for three blocks.
    private static readonly double[] OfficialSegmentSums =
    {
        0.17592011683946862, 0.10195596222609712, 0.022966003270618544, -0.05016237833900866, -0.1743541891238597,
        -0.0567247055097127, 0.0, 0.0, -0.04325886874474228, -0.004355374032130779, -0.02158977659000657,
        0.0027641283494744383, -0.012447474996138203, 0.0014561111146909737, -0.009069747181305763,
        0.0018209115364305273, -0.0030830587183605573, 0.0002946604799055786, -0.00370461656652252,
        -0.0018816011233174807, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.122869414597943e-05,
        1.2312072306982072e-05, 0.0001297250917143885, 2.81443716789463e-05, 7.182677819937785e-05,
        9.01767037494537e-06, 7.380260354287865e-05, 2.069878343109725e-05, -9.108024109643405e-05,
        1.7063936639582372e-06, -4.814104172808397e-05, 4.257419244729835e-05
    };

    private static readonly double[] OfficialSegmentSquares =
    {
        1.004054652495032, 0.013360988722129444, 0.0026796415167143865, 0.037925838842275905, 0.005545851610607087,
        0.0013722559762438743, 0.0, 0.0, 0.0016253641410762997, 1.0930995303228085e-05, 0.00026264217673263146,
        1.5612544901436597e-05, 0.00011706556421216656, 2.190002662714418e-06, 1.4981540896868952e-05,
        8.590896179755508e-06, 0.00011986856530242087, 8.682479841818588e-08, 0.00010002248923333956,
        2.762374402175289e-06, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.425194651766917e-09,
        1.455983647048108e-10, 1.7867987391498062e-09, 1.7791868474638524e-10, 2.1175178692217138e-09,
        5.362561846920248e-11, 1.612185140456822e-09, 2.515468372770603e-10, 5.423784641781681e-09,
        2.9117793363968173e-12, 5.51772854933905e-09, 9.065048477526723e-10
    };

    private static readonly double[][] TorchAdam =
    {
        new[] { 0.49900000003333334, -0.24900000000833333, 1.0, -0.000999999996, 2.000999999000001 },
        new[] { 0.4991680053887456, -0.2488745275672573, 0.9993539418657941, -0.0010504640485894314, 2.0006821488321647 },
        new[] { 0.49917972688754825, -0.24883755554869932, 0.999215918281644, -0.0011395216358747184, 2.0003296516875504 },
    };

    /// <summary>The tensor sizes in parameter order, as in the transcription's <c>layout</c>.</summary>
    private static int[][] Segments()
    {
        var segments = new List<int[]>
        {
            new[] { Width, Width }, new[] { 2 * Width, Width }, new[] { 1, 2 * Width },
            new[] { Width, Width }, new[] { 2 * Width, Width }, new[] { 1, 2 * Width },
            new[] { 1, Width }, new[] { 1, 1 },
        };
        foreach (int fanIn in new[] { 2 * Ways + 1, 2 * Ways + 1, 20 })
        {
            int input = fanIn;
            foreach (int output in new[] { Hidden, Hidden, 1 })
            {
                segments.Add(new[] { output, input });
                segments.Add(new[] { 1, output });
                segments.Add(new[] { 2 * output, input });
                segments.Add(new[] { 1, 2 * output });
                input = output;
            }
        }

        return segments.ToArray();
    }

    private static int[] Offsets() => Segments().Select(s => s[0] * s[1]).Aggregate(new List<int> { 0 }, (o, n) => { o.Add(o[o.Count - 1] + n); return o; }).ToArray();

    private static double[] Flat() => Enumerable.Range(0, Total).Select(k => 0.3 * Math.Sin(0.37 * k + 0.11)).ToArray();

    /// <summary>The transductive network a copy of the inductive one; the regularizer's first block blind to L1.</summary>
    private static double[] Neutral()
    {
        var w = Flat();
        var offsets = Offsets();
        for (int s = 0; s < 12; s++)
            Array.Copy(w, offsets[8 + s], w, offsets[20 + s], offsets[9 + s] - offsets[8 + s]);
        foreach (int s in new[] { 32, 34 })
        {
            int columns = Segments()[s][1];
            for (int k = offsets[s]; k < offsets[s + 1]; k++)
                if ((k - offsets[s]) % columns % 4 == 2) w[k] = 0;
        }

        return w;
    }

    private static Tensor<double> Embeddings()
    {
        var x = new Tensor<double>(new[] { SupportRows + QueryRows, Width });
        for (int i = 0; i < SupportRows + QueryRows; i++)
        {
            int hot = i < SupportRows ? i / 2 : (i - SupportRows) % 3;
            for (int j = 0; j < Width; j++) x[i, j] = 0.9 + 0.1 * Math.Sin(1.3 * i + 0.7 * j) + (j == hot ? 0.8 : 0.0);
        }

        return x;
    }

    private static NeuralNetwork<double> Extractor(int width)
    {
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: width, outputSize: width,
            layers: new List<ILayer<double>> { new DenseLayer<double>(width) }) { RandomSeed = 3 });
        net.Predict(new Tensor<double>(new[] { 1, width }));
        var identity = new double[width * width + width];
        for (int i = 0; i < width; i++) identity[i * width + i] = 1;
        net.SetParameters(new Vector<double>(identity));
        return net;
    }

    private static NPBMLAlgorithm<double, Tensor<double>, Tensor<double>> Learner(bool firstOrder = false) => new(
        new NPBMLOptions<double, Tensor<double>, Tensor<double>>(Extractor(Width))
        {
            AdaptationSteps = 2, LossNetworkHiddenSize = Hidden, NumMetaIterations = 4, UseFirstOrder = firstOrder, RandomSeed = 1,
        });

    private static void Close(double expected, double actual, string what)
        => Assert.True(Math.Abs(expected - actual) <= 1e-9 * Math.Max(1.0, Math.Abs(expected)), $"{what}: expected {expected:R}, got {actual:R}");

    private static (double Loss, double[] Gradient, double[] Logits) Run(double[] weights, bool firstOrder = false)
    {
        var learner = Learner(firstOrder);
        learner.SizeForTesting(Width, Ways);
        learner.SetMetaWeightsForTesting(new Vector<double>(weights));
        var (loss, gradient, logits) = learner.EpisodeForTesting(Embeddings(), SupportLabels, QueryLabels);
        return (loss, gradient.ToArray(), logits.ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void Matches_the_paper_transcription_after_two_inner_steps()
    {
        var (loss, gradient, logits) = Run(Flat());
        Close(PaperLoss, loss, "query loss");
        for (int i = 0; i < PaperLogits.Length; i++) Close(PaperLogits[i], logits[i], $"query logit {i}");
        Assert.Equal(Total, gradient.Length);
        for (int i = 0; i < Total; i++) Close(PaperGradient[i], gradient[i], $"meta-gradient {i}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Matches_the_authors_code_where_it_and_the_paper_agree()
    {
        var (loss, gradient, logits) = Run(Neutral());
        Close(OfficialLoss, loss, "query loss");
        for (int i = 0; i < OfficialLogits.Length; i++) Close(OfficialLogits[i], logits[i], $"query logit {i}");

        // The authors' gradient from ours: their inductive network carries both terms, their transductive network
        // and output row get nothing, and the L1 columns of the regularizer's first block are not compared.
        var offsets = Offsets();
        var segments = Segments();
        var official = (double[])gradient.Clone();
        for (int k = offsets[20]; k < offsets[32]; k++)
        {
            official[k - offsets[20] + offsets[8]] += gradient[k];
            official[k] = 0;
        }

        for (int k = offsets[6]; k < offsets[8]; k++) official[k] = 0;
        foreach (int s in new[] { 32, 34 })
            for (int k = offsets[s]; k < offsets[s + 1]; k++)
                if ((k - offsets[s]) % segments[s][1] % 4 == 2) official[k] = 0;

        for (int s = 0; s < segments.Length; s++)
        {
            var part = official.Skip(offsets[s]).Take(offsets[s + 1] - offsets[s]).ToArray();
            Close(OfficialSegmentSums[s], part.Sum(), $"gradient sum of tensor {s}");
            Close(OfficialSegmentSquares[s], part.Sum(v => v * v), $"gradient sum of squares of tensor {s}");
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void First_order_gives_the_loss_networks_no_meta_gradient()
    {
        var (_, gradient, _) = Run(Flat(), firstOrder: true);
        int lossNetworks = Offsets()[8];
        Assert.All(gradient.Skip(lossNetworks), g => Assert.Equal(0.0, g));
        Assert.Contains(gradient.Take(lossNetworks), g => Math.Abs(g) > 1e-8);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Outer_step_is_torch_Adam_with_cosine_decay_to_a_tenth()
    {
        // torch.optim.Adam(lr=1e-3) with CosineAnnealingLR(T_max=4, eta_min=1e-4), three steps.
        var learner = new NPBMLAlgorithm<double, Tensor<double>, Tensor<double>>(
            new NPBMLOptions<double, Tensor<double>, Tensor<double>>(Extractor(Width)) { OuterLearningRate = 1e-3, NumMetaIterations = 4 });
        learner.SetMetaWeightsForTesting(new Vector<double>(new[] { 0.5, -0.25, 1.0, 0.0, 2.0 }));
        var gradients = new[]
        {
            new[] { 0.3, -1.2, 0.0, 2.5, -0.01 }, new[] { -0.4, 0.8, 1.5, -2.0, 0.02 }, new[] { 0.1, 0.1, -0.7, 0.6, 3.0 },
        };
        for (int step = 0; step < gradients.Length; step++)
        {
            learner.OuterStepForTesting(new Vector<double>(gradients[step]));
            var weights = learner.GetMetaWeightsForTesting().ToArray();
            for (int i = 0; i < weights.Length; i++) Close(TorchAdam[step][i], weights[i], $"step {step + 1}, weight {i}");
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Defaults_are_the_authors()
    {
        var options = new NPBMLOptions<double, Tensor<double>, Tensor<double>>(Extractor(Width));
        Assert.Equal(0.01, options.InnerLearningRate);
        Assert.Equal(0.9, options.InnerMomentum);
        Assert.Equal(0.0005, options.InnerWeightDecay);
        Assert.Equal(5, options.AdaptationSteps);
        Assert.Equal(0.00001, options.OuterLearningRate);
        Assert.Equal(60000, options.NumMetaIterations);
        Assert.Equal(4, options.MetaBatchSize);
        Assert.Equal(40, options.LossNetworkHiddenSize);
        Assert.False(options.UseFirstOrder);
        Assert.Null(options.TaskEncoder);
        Assert.Null(options.GradientClipThreshold);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData("InnerMomentum")]
    [InlineData("InnerWeightDecay")]
    [InlineData("LossNetworkHiddenSize")]
    [InlineData("AdaptationSteps")]
    [InlineData("InnerLearningRate")]
    public void Out_of_range_settings_are_rejected(string setting)
    {
        var options = new NPBMLOptions<double, Tensor<double>, Tensor<double>>(Extractor(Width));
        switch (setting)
        {
            case "InnerMomentum": options.InnerMomentum = 1.0; break;
            case "InnerWeightDecay": options.InnerWeightDecay = -0.1; break;
            case "LossNetworkHiddenSize": options.LossNetworkHiddenSize = 0; break;
            case "AdaptationSteps": options.AdaptationSteps = 0; break;
            default: options.InnerLearningRate = double.NaN; break;
        }

        Assert.False(options.IsValid());
        Assert.Throws<ArgumentException>(() => new NPBMLAlgorithm<double, Tensor<double>, Tensor<double>>(options));
    }

    /// <summary>
    /// The classifier starts as copies of one row, so only the inner loop on the support labels tells the classes apart:
    /// renaming the support classes renames the predictions.
    /// </summary>
    [Theory]
    [Trait("category", "unit")]
    [InlineData(0, 1, 2)]
    [InlineData(2, 0, 1)]
    [InlineData(1, 2, 0)]
    public void Adapted_predictions_follow_the_support_labels(int a, int b, int c)
    {
        var rename = new[] { a, b, c };
        var x = Embeddings();
        var support = new Tensor<double>(new[] { SupportRows, Width });
        var query = new Tensor<double>(new[] { QueryRows, Width });
        for (int i = 0; i < SupportRows; i++) for (int j = 0; j < Width; j++) support[i, j] = x[i, j];
        for (int i = 0; i < QueryRows; i++) for (int j = 0; j < Width; j++) query[i, j] = x[SupportRows + i, j];
        var task = new MetaLearningTask<double, Tensor<double>, Tensor<double>>
        {
            SupportSetX = support, QuerySetX = query,
            SupportSetY = new Tensor<double>(new[] { SupportRows }, new Vector<double>(SupportLabels.Select(l => (double)rename[l]).ToArray())),
            QuerySetY = new Tensor<double>(new[] { QueryRows }, new Vector<double>(QueryLabels.Select(l => (double)rename[l]).ToArray())),
            NumWays = Ways, NumShots = 2, NumQueryPerClass = 2,
        };
        var learner = new NPBMLAlgorithm<double, Tensor<double>, Tensor<double>>(
            new NPBMLOptions<double, Tensor<double>, Tensor<double>>(Extractor(Width)) { InnerLearningRate = 0.1, RandomSeed = 7 });

        var logits = learner.Adapt(task).Predict(query).ToArray();
        Assert.Equal(QueryRows * Ways, logits.Length);
        for (int i = 0; i < QueryRows; i++)
        {
            int predicted = Enumerable.Range(0, Ways).OrderByDescending(k => logits[i * Ways + k]).First();
            Assert.Equal(rename[QueryLabels[i]], predicted);
        }
    }

    /// <summary>
    /// The initial output bias is exactly 0, where the norm's square root and the absolute value have no finite
    /// derivative; the regularizer's inputs must still give finite gradients there, as PyTorch's do.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Freshly_initialized_weights_give_finite_meta_gradients()
    {
        var learner = new NPBMLAlgorithm<double, Tensor<double>, Tensor<double>>(
            new NPBMLOptions<double, Tensor<double>, Tensor<double>>(Extractor(Width)) { AdaptationSteps = 1, RandomSeed = 7 });
        var (loss, gradient, logits) = learner.EpisodeForTesting(Embeddings(), SupportLabels, QueryLabels);
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));
        Assert.All(gradient.ToArray(), g => Assert.False(double.IsNaN(g) || double.IsInfinity(g)));
        Assert.All(logits.ToArray(), v => Assert.False(double.IsNaN(v)));
    }
}

/*
The float64 PyTorch transcription behind the expected values (torch 2.x, no other dependency):

"""Vector-space transcription of the official NPBML (Decadz/Neural-Procedural-Bias-Meta-Learning):
adaconvnet.py (_FiLMConvBlock -> Linear, _FiLMWarpBlock, _PermutationInvariantClassifier), adalossnet.py
(AdaLossNetwork, _FiLMLinearBlock, SmoothLeakyRelU), meta_learning_npbml.py (higher inner loop, Adam outer step).
official=True reproduces the repository's code verbatim, including three deviations from the paper:
  (a) the transductive term calls the inductive network, (b) "l1" is the L2 norm,
  (c) reset_classifier assigns .data, so the output cone gets no meta-gradient.
official=False follows the paper (separate transductive network, true L1 norm, differentiable head reset)."""
import math, sys, json, torch
torch.set_default_dtype(torch.float64)
F = torch.nn.functional

d, C, H, P = 4, 3, 5, 5
S, Q = 6, 6
STEPS, LR, MOM, WD = 2, 0.01, 0.9, 0.0005
META_LR, ETA_MIN, T_MAX = 1e-5, 1e-6, 60000

X = torch.tensor([[0.9 + 0.1 * math.sin(1.3 * i + 0.7 * j) + (0.8 if j == (i // 2 if i < S else (i - S) % 3) else 0.0)
                   for j in range(d)] for i in range(S + Q)])
ys = torch.tensor([0, 0, 1, 1, 2, 2]); yq = torch.tensor([0, 1, 2, 0, 1, 2])

def film_mlp_sizes(fan_in):
    return [(H, fan_in), (H, H), (1, H)]

# Flat meta layout (row-major, torch Linear weight [out, in]).
layout = [("Wa", (d, d)), ("FaW", (2 * d, d)), ("Fab", (2 * d,)),
          ("Ww", (d, d)), ("FwW", (2 * d, d)), ("Fwb", (2 * d,)),
          ("cw", (d,)), ("cb", (1,))]
for net, fan in (("ind", 2 * C + 1), ("trn", 2 * C + 1), ("reg", 4 * P)):
    for b, (o, i) in enumerate(film_mlp_sizes(fan)):
        layout += [(f"{net}{b}W", (o, i)), (f"{net}{b}b", (o,)), (f"{net}{b}FW", (2 * o, i)), (f"{net}{b}Fb", (2 * o,))]
total = sum(math.prod(s) for _, s in layout)
flat = torch.tensor([0.3 * math.sin(0.37 * k + 0.11) for k in range(total)])

def unpack(v):
    out, k = {}, 0
    for name, shape in layout:
        n = math.prod(shape); out[name] = v[k:k + n].reshape(shape); k += n
    return out

def neutralize(m):
    # Weights for which the official quirks change no value: transductive = inductive, l1 columns unused.
    m = {k: v.clone() for k, v in m.items()}
    for b in range(3):
        for s in ("W", "b", "FW", "Fb"):
            m[f"trn{b}{s}"] = m[f"ind{b}{s}"].clone()
    cols = [4 * p + 2 for p in range(P)]
    m["reg0W"][:, cols] = 0; m["reg0FW"][:, cols] = 0
    return m

def bn(z):
    mu = z.mean(0, keepdim=True); var = z.var(0, unbiased=False, keepdim=True)
    return (z - mu) / torch.sqrt(var + 1e-5)

def film(x, W, b):
    g, be = (x @ W.T + b).mean(0).chunk(2)
    return g, be

def forward(x, base, m):
    Wa, FaW, Fab, OW, Ob = base
    z = bn(x @ Wa.T); g, b = film(x, FaW, Fab); h = F.relu((1 + g) * z + b)
    z = bn(h @ m["Ww"].T); g, b = film(h, m["FwW"], m["Fwb"]); h = (1 + g) * z + b
    return h @ OW.T + Ob

def smooth_leaky(x): return 0.25 * x + 0.75 * F.softplus(x, beta=5)

def film_mlp(x, m, net):
    for b in range(3):
        z = x @ m[f"{net}{b}W"].T + m[f"{net}{b}b"]
        g, be = film(x, m[f"{net}{b}FW"], m[f"{net}{b}Fb"])
        z = (1 + g) * z + be
        x = F.relu(z) if b < 2 else smooth_leaky(z)
    return x

def learned_loss(fx, y, task_emb, base, m, official):
    fs, fq = fx[:S], fx[S:]
    task = F.cross_entropy(fs, y)
    ind = film_mlp(torch.cat((fs, F.one_hot(y, C).double(), F.cross_entropy(fs, y, reduction="none").unsqueeze(1)), 1), m, "ind").mean()
    tq = torch.argmax(task_emb, 1)
    trn = film_mlp(torch.cat((fq, task_emb, F.cross_entropy(fq, tq, reduction="none").unsqueeze(1)), 1), m,
                   "ind" if official else "trn").mean()
    stats = []
    for p in base:
        mu, sd = torch.mean(p.detach()), torch.std(p.detach())
        l1 = torch.norm(p, p=2) if official else p.abs().sum()
        stats.append(torch.stack((mu, sd, l1, torch.norm(p, p=2))))
    reg = film_mlp(torch.cat(stats).unsqueeze(0), m, "reg")
    return task + ind + trn + reg

def prototype_scores(e):
    protos = torch.stack([e[:S][ys == c].mean(0) for c in range(C)])
    dist = ((e[S:, None, :] - protos[None]) ** 2).sum(-1)
    return torch.softmax(-dist, 1)

def episode(m, official):
    task_emb = prototype_scores(X).detach()
    cw, cb = m["cw"], m["cb"]
    if official:
        OW, Ob = cw.detach().repeat(C, 1).requires_grad_(), cb.detach().repeat(C).requires_grad_()
    else:
        OW, Ob = cw.unsqueeze(0).repeat(C, 1), cb.repeat(C)
    base = [m["Wa"], m["FaW"], m["Fab"], OW, Ob]
    bufs = None
    for _ in range(STEPS):
        loss = learned_loss(forward(X, base, m), ys, task_emb, base, m, official)
        grads = torch.autograd.grad(loss.sum(), base, create_graph=True)
        new, nb = [], []
        for i, (p, g) in enumerate(zip(base, grads)):
            g = g + WD * p
            buf = g if bufs is None else MOM * bufs[i] + g
            nb.append(buf)
            new.append(p - LR * (g + MOM * buf))
        base, bufs = new, nb
    logits_q = forward(X[S:], base, m)
    return F.cross_entropy(logits_q, yq), logits_q

def run(official, neutral):
    m0 = unpack(flat)
    if neutral: m0 = neutralize(m0)
    v = torch.cat([m0[n].reshape(-1) for n, _ in layout]).clone().requires_grad_()
    m = unpack(v)
    loss, logits = episode(m, official)
    (grad,) = torch.autograd.grad(loss, v, allow_unused=True)
    if grad is None: grad = torch.zeros_like(v)
    # One Adam step (torch defaults) at the cosine schedule's first learning rate.
    g = grad.detach(); b1, b2, eps = 0.9, 0.999, 1e-8
    mt = (1 - b1) * g; vt = (1 - b2) * g * g
    lr = ETA_MIN + (META_LR - ETA_MIN) * (1 + math.cos(math.pi * 0 / T_MAX)) / 2
    denom = (vt.sqrt() / math.sqrt(1 - b2)) + eps
    stepped = v.detach() - (lr / (1 - b1)) * mt / denom
    return {"loss": loss.item(), "logits": logits.detach().reshape(-1).tolist(), "grad": g.tolist(),
            "stepped": stepped.tolist(), "meta": v.detach().tolist()}

# Run with official=False on flat (the paper) and official=True on neutralize(flat) (the authors' code); the test's
# expected values are their losses, query logits and meta-gradients (the latter as per-tensor sums and sums of squares).
*/
